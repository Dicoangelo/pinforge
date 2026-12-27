"""Rotated-Domain Zero-Inverse-Transform Fused Triton FlashDecoding for PinForge-QuasiQuant v2.0.

Theorem 3 (Orthogonal Commutation of Attention):
For orthonormal transforms U_K, U_V (U^T U = I_D), quantized prefix keys
    k_hat_t = mu_K + U_K^T z_{K,t}
and quantized prefix values
    v_hat_t = U_V^T z_{V,t}
satisfy BOTH:
  1. Logits:  <q, k_hat_t> = <q, mu_K> + <U_K q, z_{K,t}>
  2. Output:  sum_t alpha_t v_hat_t = U_V^T (sum_t alpha_t z_{V,t})

Consequently, decode attention NEVER materializes BF16 K/V in HBM and NEVER runs O(T) inverse
transforms! Instead, we rotate the single query vector ONCE (q_rot = U_K q), stream ONLY packed
2-bit/4-bit uint8 K/V bytes directly from HBM in a fused online-softmax FlashDecoding Triton
kernel, accumulate o_rot = sum_t alpha_t z_{V,t} in SRAM, and un-rotate ONCE (o = U_V^T o_rot).
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from pinforge.kernels.quasiquant_torch import (
    PackedQuasiQuantTensor,
    _device_key,
    get_lloyd_max_torch,
    get_torch_fwht_plan,
)

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_FLASH_AVAILABLE = bool(torch.cuda.is_available())
except Exception:
    triton = None
    tl = None
    TRITON_FLASH_AVAILABLE = False


if triton is not None and tl is not None:

    @triton.jit
    def _pinforge_flash_decode_kernel(
        q_rot_ptr,  # (B * H_q, D) float32/fp16/bf16 (already rotated by U_K)
        q_mu_bias_ptr,  # (B * H_q,) float32 scalar <q, mu_K> * sm_scale (or dummy if not HAS_MU)
        k_packed_ptr,  # (B * H_kv, T, PACKED_D) uint8
        k_scale_ptr,  # (B * H_kv, T) fp16
        v_packed_ptr,  # (B * H_kv, T, PACKED_D) uint8
        v_scale_ptr,  # (B * H_kv, T) fp16
        k_cent_ptr,  # (2^BITS,) float32 (pre-scaled by 1/sqrt(D))
        v_cent_ptr,  # (2^BITS,) float32 (pre-scaled by 1/sqrt(D))
        out_rot_ptr,  # (B * H_q, D) float32 (rotated output o_rot; un-rotated once outside!)
        T,
        GQA_GROUPS: tl.constexpr,
        SM_SCALE,
        HAS_MU: tl.constexpr,
        BITS: tl.constexpr,
        CODES_PER_BYTE: tl.constexpr,
        MASK_VAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Single-launch fused rotated-domain quantized-KV FlashDecoding (1 program per (b, h_q))."""
        bh_q = tl.program_id(0)
        bh_kv = bh_q // GQA_GROUPS

        d_offs = tl.arange(0, BLOCK_D)
        byte_col = d_offs // CODES_PER_BYTE
        shift_amt = (d_offs % CODES_PER_BYTE) * BITS

        q_rot = tl.load(q_rot_ptr + bh_q * BLOCK_D + d_offs).to(tl.float32) * SM_SCALE
        mu_bias = tl.load(q_mu_bias_ptr + bh_q).to(tl.float32) if HAS_MU else 0.0

        # Online FlashAttention state across the entire prefix T
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        k_base = k_packed_ptr + bh_kv * T * PACKED_D
        ks_base = k_scale_ptr + bh_kv * T
        v_base = v_packed_ptr + bh_kv * T * PACKED_D
        vs_base = v_scale_ptr + bh_kv * T

        for t_start in range(0, T, BLOCK_T):
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < T

            # Stream packed uint8 K directly from HBM (4x-7.5x less bandwidth than BF16!)
            k_raw = tl.load(
                k_base + t_offs[:, None] * PACKED_D + byte_col[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            k_codes = (k_raw >> shift_amt[None, :]) & MASK_VAL
            k_sc = tl.load(ks_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            z_k = tl.load(k_cent_ptr + k_codes).to(tl.float32) * k_sc[:, None]

            # Exact rotated dot product <q_rot, z_k> + <q, mu_K>
            scores = tl.sum(z_k * q_rot[None, :], axis=1) + mu_bias
            scores = tl.where(t_mask, scores, -float("inf"))

            # Online numerically stable softmax update
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            p = tl.where(t_mask, p, 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            # Stream packed uint8 V directly from HBM and accumulate in rotated domain
            v_raw = tl.load(
                v_base + t_offs[:, None] * PACKED_D + byte_col[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            v_codes = (v_raw >> shift_amt[None, :]) & MASK_VAL
            v_sc = tl.load(vs_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            z_v = tl.load(v_cent_ptr + v_codes).to(tl.float32) * v_sc[:, None]

            acc = acc * alpha + tl.sum(z_v * p[:, None], axis=0)
            m_i = m_new
            l_i = l_new

        out_rot = acc / tl.maximum(l_i, 1e-12)
        tl.store(out_rot_ptr + bh_q * BLOCK_D + d_offs, out_rot)


def pinforge_flash_decode(
    q: torch.Tensor,
    packed_k: PackedQuasiQuantTensor,
    packed_v: PackedQuasiQuantTensor,
    *,
    sm_scale: float | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Single-token decode attention directly on packed uint8 PinForge-QuasiQuant K/V.

    Args:
        q: Query tensor of shape (B, H_q, 1, D) (FP16/BF16/FP32).
        packed_k: PackedQuasiQuantTensor of shape (B, H_kv, T, D), bits in {2, 4}.
        packed_v: PackedQuasiQuantTensor of shape (B, H_kv, T, D), bits in {2, 4}.
        sm_scale: Softmax scale (defaults to 1 / sqrt(D)).
    Returns:
        Attention output tensor of shape (B, H_q, 1, D) matching q.dtype.
    """
    if q.ndim != 4 or q.shape[2] != 1:
        raise ValueError(f"pinforge_flash_decode expects q shape (B, H_q, 1, D), got {tuple(q.shape)}")
    bsz, h_q, _, d = q.shape
    b_k, h_kv, t_len, _ = packed_k.packed.shape
    d_k = int(packed_k.dim)
    if bsz != b_k or d != d_k or (h_q % h_kv) != 0:
        raise ValueError(
            f"Incompatible shapes: q={tuple(q.shape)}, packed_k=({b_k}, {h_kv}, {t_len}, {d_k})"
        )
    if packed_k.bits != packed_v.bits or packed_k.bits not in (2, 4):
        raise ValueError(f"Fused flash decode supports matching 2-bit or 4-bit K/V, got K={packed_k.bits}, V={packed_v.bits}")

    gqa_groups = h_q // h_kv
    scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)
    dev_key = _device_key(q.device)
    plan_k = get_torch_fwht_plan(d, packed_k.rounds, packed_k.seed, dev_key)
    plan_v = get_torch_fwht_plan(d, packed_v.rounds, packed_v.seed, dev_key)
    assert plan_k.ortho_fwd is not None and plan_v.ortho_inv is not None

    # Rotate SINGLE query vector once: q_rot = q @ ortho_fwd (forward orthogonal matrix)
    q_f32 = q.reshape(bsz * h_q, d).to(torch.float32)
    q_rot = torch.matmul(q_f32, plan_k.ortho_fwd).contiguous()

    # Optional <q, mu_K> * sm_scale scalar bias per query head (exact for centered heads!)
    has_mu = packed_k.channel_mean is not None
    if has_mu:
        assert packed_k.channel_mean is not None
        mu_f32 = packed_k.channel_mean.reshape(bsz, h_kv, d).to(torch.float32)
        if gqa_groups > 1:
            mu_exp = mu_f32.repeat_interleave(gqa_groups, dim=1).reshape(bsz * h_q, d)
        else:
            mu_exp = mu_f32.reshape(bsz * h_q, d)
        q_mu_bias = (torch.sum(q_f32 * mu_exp, dim=-1) * scale).contiguous()
    else:
        q_mu_bias = torch.empty((bsz * h_q,), device=q.device, dtype=torch.float32)

    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    c_k, _ = get_lloyd_max_torch(packed_k.bits, packed_k.beta, dev_key)
    c_v, _ = get_lloyd_max_torch(packed_v.bits, packed_v.beta, dev_key)
    k_cent = (c_k.to(torch.float32) * inv_sqrt_d).contiguous()
    v_cent = (c_v.to(torch.float32) * inv_sqrt_d).contiguous()

    if use_triton and TRITON_FLASH_AVAILABLE and q.is_cuda:
        codes_per_byte = 8 // packed_k.bits
        mask_val = (1 << packed_k.bits) - 1
        packed_d = d // codes_per_byte
        out_rot = torch.empty((bsz * h_q, d), device=q.device, dtype=torch.float32)
        block_t = 64 if t_len >= 64 else 32
        _pinforge_flash_decode_kernel[(bsz * h_q,)](
            q_rot,
            q_mu_bias,
            packed_k.packed.contiguous(),
            packed_k.scale.squeeze(-1).contiguous(),
            packed_v.packed.contiguous(),
            packed_v.scale.squeeze(-1).contiguous(),
            k_cent,
            v_cent,
            out_rot,
            t_len,
            GQA_GROUPS=gqa_groups,
            SM_SCALE=scale,
            HAS_MU=has_mu,
            BITS=packed_k.bits,
            CODES_PER_BYTE=codes_per_byte,
            MASK_VAL=mask_val,
            BLOCK_T=block_t,
            BLOCK_D=d,
            PACKED_D=packed_d,
            num_warps=4,
        )
        # Single inverse transform on the 1 output vector: o = o_rot @ ortho_inv
        out = torch.matmul(out_rot, plan_v.ortho_inv).to(q.dtype).view(bsz, h_q, 1, d)
        return out

    # Exact PyTorch rotated-domain reference (CPU / MPS / parity test)
    codes_per_byte = 8 // packed_k.bits
    mask_val = (1 << packed_k.bits) - 1
    shifts = torch.arange(codes_per_byte, device=q.device, dtype=torch.int32) * packed_k.bits

    def _unpack_z(pq: PackedQuasiQuantTensor, cent: torch.Tensor) -> torch.Tensor:
        raw = pq.packed.to(torch.int32)  # (B, H_kv, T, packed_d)
        codes = ((raw.unsqueeze(-1) >> shifts) & mask_val).reshape(bsz, h_kv, t_len, d)
        return cent[codes] * pq.scale.to(torch.float32)

    z_k = _unpack_z(packed_k, k_cent)  # (B, H_kv, T, D)
    z_v = _unpack_z(packed_v, v_cent)
    if gqa_groups > 1:
        z_k = z_k.repeat_interleave(gqa_groups, dim=1)
        z_v = z_v.repeat_interleave(gqa_groups, dim=1)

    q_rot_4d = q_rot.view(bsz, h_q, 1, d) * scale
    scores = torch.matmul(q_rot_4d, z_k.transpose(-1, -2)).squeeze(-2)  # (B, H_q, T)
    if has_mu:
        scores = scores + q_mu_bias.view(bsz, h_q, 1)
    probs = torch.softmax(scores, dim=-1).unsqueeze(-2)  # (B, H_q, 1, T)
    out_rot = torch.matmul(probs, z_v).reshape(bsz * h_q, d)
    out = torch.matmul(out_rot, plan_v.ortho_inv).to(q.dtype).view(bsz, h_q, 1, d)
    return out


def benchmark_flash_decode_vs_bf16(
    *,
    seq_lens: tuple[int, ...] = (4096, 8192, 16384, 32768),
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    bits_list: tuple[int, ...] = (4, 2),
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    warmup: int = 10,
    iters: int = 50,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Benchmark Fused Rotated-Domain Triton FlashDecoding vs uncompressed BF16 SDPA + materialize."""
    from pinforge.kernels.quasiquant_torch import quasiquant_decode, quasiquant_encode

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows: list[dict[str, Any]] = []

    def _sync() -> None:
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    with torch.no_grad():
        q = torch.randn((1, num_q_heads, 1, head_dim), generator=gen, dtype=torch.float32).to(dev, dtype)
        for t_len in seq_lens:
            k_full = torch.randn((1, num_kv_heads, t_len, head_dim), generator=gen, dtype=torch.float32).to(dev, dtype)
            v_full = torch.randn((1, num_kv_heads, t_len, head_dim), generator=gen, dtype=torch.float32).to(dev, dtype)

            def _sdpa_bf16(k_t: torch.Tensor = k_full, v_t: torch.Tensor = v_full) -> torch.Tensor:
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k_t, v_t, enable_gqa=(num_q_heads != num_kv_heads)
                )

            for _ in range(warmup):
                _sdpa_bf16()
            _sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                _sdpa_bf16()
            _sync()
            bf16_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)

            for bits in bits_list:
                pk = quasiquant_encode(k_full, bits=bits, seed=seed, center_channels=True)
                pv = quasiquant_encode(v_full, bits=bits, seed=seed + 1009, center_channels=False)

                # Parity check vs materialize-then-SDPA on exact same packed K/V!
                k_dec = quasiquant_decode(pk, out_dtype=dtype)
                v_dec = quasiquant_decode(pv, out_dtype=dtype)
                ref_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k_dec, v_dec, enable_gqa=(num_q_heads != num_kv_heads)
                )
                fused_out = pinforge_flash_decode(q, pk, pv, use_triton=True)
                max_abs_err = float((ref_out.float() - fused_out.float()).abs().max().item())
                cos_sim = float(
                    torch.nn.functional.cosine_similarity(
                        ref_out.float().reshape(-1), fused_out.float().reshape(-1), dim=0
                    ).item()
                )

                for _ in range(warmup):
                    pinforge_flash_decode(q, pk, pv, use_triton=True)
                _sync()
                t1 = time.perf_counter()
                for _ in range(iters):
                    pinforge_flash_decode(q, pk, pv, use_triton=True)
                _sync()
                fused_ms = (time.perf_counter() - t1) * 1000.0 / float(iters)

                rows.append(
                    {
                        "seq_len": t_len,
                        "bits": bits,
                        "bf16_sdpa_ms": bf16_ms,
                        "pinforge_flash_decode_ms": fused_ms,
                        "speedup_vs_bf16_sdpa": bf16_ms / max(fused_ms, 1e-9),
                        "parity_max_abs_err": max_abs_err,
                        "parity_cosine": cos_sim,
                        "packed_kv_mb": (pk.nbytes_total() + pv.nbytes_total()) / (1024 ** 2),
                        "bf16_kv_mb": (k_full.nbytes + v_full.nbytes) / (1024 ** 2),
                    }
                )
            del k_full, v_full
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    return {
        "device": device,
        "triton_flash_active": bool(TRITON_FLASH_AVAILABLE and device.startswith("cuda")),
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "cells": rows,
    }
