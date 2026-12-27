"""Rotated-Domain Zero-Inverse-Transform Split-K Fused Triton FlashDecoding (PinForge v2.0).

Theorem 3 (Orthogonal Commutation of Attention):
For orthonormal transforms U_K, U_V (U^T U = I_D), quantized prefix keys
    k_hat_t = mu_K + U_K^T z_{K,t}
and quantized prefix values
    v_hat_t = U_V^T z_{V,t}
satisfy BOTH:
  1. Logits:  <q, k_hat_t> = <q, mu_K> + <U_K q, z_{K,t}>
  2. Output:  sum_t alpha_t v_hat_t = U_V^T (sum_t alpha_t z_{V,t})

High-Throughput Split-K Triton Architecture:
- Splits sequence length T across NUM_SPLITS parallel threadblocks -> saturates all 108 SMs on A100.
- Coalesced PACKED_D-wide uint8 HBM loads (32 B/tok at 2-bit, 64 B/tok at 4-bit — ZERO redundant reads).
- Register-resident Lloyd-Max centroid LUT for 2-bit (c0..c3 loaded once before the loop — ZERO HBM gathers).
- Online FlashAttention softmax per split + microsecond split-reduction epilogue.
- Single query rotation (q_rot = U_K q) and single output inverse rotation (o = U_V^T o_rot).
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
    def _pinforge_flash_decode_2bit_splitk_kernel(
        q_rot_ptr,  # (B * H_q, D) float32
        q_mu_bias_ptr,  # (B * H_q,) float32
        k_packed_ptr,  # (B * H_kv, T, 32) uint8
        k_scale_ptr,  # (B * H_kv, T) fp16
        v_packed_ptr,  # (B * H_kv, T, 32) uint8
        v_scale_ptr,  # (B * H_kv, T) fp16
        kc0,
        kc1,
        kc2,
        kc3,
        vc0,
        vc1,
        vc2,
        vc3,
        mid_o_ptr,  # (B * H_q, NUM_SPLITS, D) float32
        mid_m_ptr,  # (B * H_q, NUM_SPLITS) float32
        mid_l_ptr,  # (B * H_q, NUM_SPLITS) float32
        T,
        GQA_GROUPS: tl.constexpr,
        SM_SCALE,
        HAS_MU: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Split-K 2-bit FlashDecoding: 1 coalesced 32B load/tok, 100% register centroid LUT."""
        bh_q = tl.program_id(0)
        split_id = tl.program_id(1)
        bh_kv = bh_q // GQA_GROUPS

        p_offs = tl.arange(0, PACKED_D)
        q_base = q_rot_ptr + bh_q * BLOCK_D
        q0 = tl.load(q_base + (4 * p_offs + 0)).to(tl.float32) * SM_SCALE
        q1 = tl.load(q_base + (4 * p_offs + 1)).to(tl.float32) * SM_SCALE
        q2 = tl.load(q_base + (4 * p_offs + 2)).to(tl.float32) * SM_SCALE
        q3 = tl.load(q_base + (4 * p_offs + 3)).to(tl.float32) * SM_SCALE
        mu_bias = tl.load(q_mu_bias_ptr + bh_q).to(tl.float32) if HAS_MU else 0.0

        tokens_per_split = tl.cdiv(T, NUM_SPLITS)
        t_begin = split_id * tokens_per_split
        t_end = tl.minimum(t_begin + tokens_per_split, T)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((PACKED_D,), dtype=tl.float32)
        acc1 = tl.zeros((PACKED_D,), dtype=tl.float32)
        acc2 = tl.zeros((PACKED_D,), dtype=tl.float32)
        acc3 = tl.zeros((PACKED_D,), dtype=tl.float32)

        k_base = k_packed_ptr + bh_kv * T * PACKED_D
        ks_base = k_scale_ptr + bh_kv * T
        v_base = v_packed_ptr + bh_kv * T * PACKED_D
        vs_base = v_scale_ptr + bh_kv * T

        for t_start in range(t_begin, t_end, BLOCK_T):
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < t_end

            # SINGLE coalesced 32-byte uint8 load per token (4x less HBM traffic than 128-wide load!)
            k_raw = tl.load(
                k_base + t_offs[:, None] * PACKED_D + p_offs[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            k0 = k_raw & 3
            k1 = (k_raw >> 2) & 3
            k2 = (k_raw >> 4) & 3
            k3 = (k_raw >> 6) & 3

            # 100% register-resident 2-bit Lloyd-Max LUT (ZERO global memory gathers!)
            zk0 = tl.where(k0 == 0, kc0, tl.where(k0 == 1, kc1, tl.where(k0 == 2, kc2, kc3)))
            zk1 = tl.where(k1 == 0, kc0, tl.where(k1 == 1, kc1, tl.where(k1 == 2, kc2, kc3)))
            zk2 = tl.where(k2 == 0, kc0, tl.where(k2 == 1, kc1, tl.where(k2 == 2, kc2, kc3)))
            zk3 = tl.where(k3 == 0, kc0, tl.where(k3 == 1, kc1, tl.where(k3 == 2, kc2, kc3)))

            k_sc = tl.load(ks_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            scores = (
                tl.sum(
                    zk0 * q0[None, :] + zk1 * q1[None, :] + zk2 * q2[None, :] + zk3 * q3[None, :],
                    axis=1,
                )
                * k_sc
                + mu_bias
            )
            scores = tl.where(t_mask, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(t_mask, tl.exp(scores - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_raw = tl.load(
                v_base + t_offs[:, None] * PACKED_D + p_offs[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            v0 = v_raw & 3
            v1 = (v_raw >> 2) & 3
            v2 = (v_raw >> 4) & 3
            v3 = (v_raw >> 6) & 3

            zv0 = tl.where(v0 == 0, vc0, tl.where(v0 == 1, vc1, tl.where(v0 == 2, vc2, vc3)))
            zv1 = tl.where(v1 == 0, vc0, tl.where(v1 == 1, vc1, tl.where(v1 == 2, vc2, vc3)))
            zv2 = tl.where(v2 == 0, vc0, tl.where(v2 == 1, vc1, tl.where(v2 == 2, vc2, vc3)))
            zv3 = tl.where(v3 == 0, vc0, tl.where(v3 == 1, vc1, tl.where(v3 == 2, vc2, vc3)))

            v_sc = tl.load(vs_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            pw = p * v_sc

            acc0 = acc0 * alpha + tl.sum(zv0 * pw[:, None], axis=0)
            acc1 = acc1 * alpha + tl.sum(zv1 * pw[:, None], axis=0)
            acc2 = acc2 * alpha + tl.sum(zv2 * pw[:, None], axis=0)
            acc3 = acc3 * alpha + tl.sum(zv3 * pw[:, None], axis=0)
            m_i = m_new
            l_i = l_new

        split_idx = bh_q * NUM_SPLITS + split_id
        tl.store(mid_m_ptr + split_idx, m_i)
        tl.store(mid_l_ptr + split_idx, l_i)
        out_base = mid_o_ptr + split_idx * BLOCK_D
        tl.store(out_base + (4 * p_offs + 0), acc0)
        tl.store(out_base + (4 * p_offs + 1), acc1)
        tl.store(out_base + (4 * p_offs + 2), acc2)
        tl.store(out_base + (4 * p_offs + 3), acc3)

    @triton.jit
    def _pinforge_flash_decode_4bit_splitk_kernel(
        q_rot_ptr,  # (B * H_q, D) float32
        q_mu_bias_ptr,  # (B * H_q,) float32
        k_packed_ptr,  # (B * H_kv, T, 64) uint8
        k_scale_ptr,  # (B * H_kv, T) fp16
        v_packed_ptr,  # (B * H_kv, T, 64) uint8
        v_scale_ptr,  # (B * H_kv, T) fp16
        k_cent_ptr,  # (16,) float32
        v_cent_ptr,  # (16,) float32
        mid_o_ptr,  # (B * H_q, NUM_SPLITS, D) float32
        mid_m_ptr,  # (B * H_q, NUM_SPLITS) float32
        mid_l_ptr,  # (B * H_q, NUM_SPLITS) float32
        T,
        GQA_GROUPS: tl.constexpr,
        SM_SCALE,
        HAS_MU: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Split-K 4-bit FlashDecoding: 1 coalesced 64B load/tok across all A100 SMs."""
        bh_q = tl.program_id(0)
        split_id = tl.program_id(1)
        bh_kv = bh_q // GQA_GROUPS

        p_offs = tl.arange(0, PACKED_D)
        q_base = q_rot_ptr + bh_q * BLOCK_D
        qe = tl.load(q_base + (2 * p_offs + 0)).to(tl.float32) * SM_SCALE
        qo = tl.load(q_base + (2 * p_offs + 1)).to(tl.float32) * SM_SCALE
        mu_bias = tl.load(q_mu_bias_ptr + bh_q).to(tl.float32) if HAS_MU else 0.0

        tokens_per_split = tl.cdiv(T, NUM_SPLITS)
        t_begin = split_id * tokens_per_split
        t_end = tl.minimum(t_begin + tokens_per_split, T)

        m_i = -float("inf")
        l_i = 0.0
        acce = tl.zeros((PACKED_D,), dtype=tl.float32)
        acco = tl.zeros((PACKED_D,), dtype=tl.float32)

        k_base = k_packed_ptr + bh_kv * T * PACKED_D
        ks_base = k_scale_ptr + bh_kv * T
        v_base = v_packed_ptr + bh_kv * T * PACKED_D
        vs_base = v_scale_ptr + bh_kv * T

        for t_start in range(t_begin, t_end, BLOCK_T):
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < t_end

            k_raw = tl.load(
                k_base + t_offs[:, None] * PACKED_D + p_offs[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            ke = k_raw & 15
            ko = (k_raw >> 4) & 15
            zke = tl.load(k_cent_ptr + ke).to(tl.float32)
            zko = tl.load(k_cent_ptr + ko).to(tl.float32)

            k_sc = tl.load(ks_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            scores = tl.sum(zke * qe[None, :] + zko * qo[None, :], axis=1) * k_sc + mu_bias
            scores = tl.where(t_mask, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(t_mask, tl.exp(scores - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_raw = tl.load(
                v_base + t_offs[:, None] * PACKED_D + p_offs[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            ve = v_raw & 15
            vo = (v_raw >> 4) & 15
            zve = tl.load(v_cent_ptr + ve).to(tl.float32)
            zvo = tl.load(v_cent_ptr + vo).to(tl.float32)

            v_sc = tl.load(vs_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            pw = p * v_sc

            acce = acce * alpha + tl.sum(zve * pw[:, None], axis=0)
            acco = acco * alpha + tl.sum(zvo * pw[:, None], axis=0)
            m_i = m_new
            l_i = l_new

        split_idx = bh_q * NUM_SPLITS + split_id
        tl.store(mid_m_ptr + split_idx, m_i)
        tl.store(mid_l_ptr + split_idx, l_i)
        out_base = mid_o_ptr + split_idx * BLOCK_D
        tl.store(out_base + (2 * p_offs + 0), acce)
        tl.store(out_base + (2 * p_offs + 1), acco)

    @triton.jit
    def _pinforge_splitk_reduce_kernel(
        mid_o_ptr,  # (B * H_q, NUM_SPLITS, D)
        mid_m_ptr,  # (B * H_q, NUM_SPLITS)
        mid_l_ptr,  # (B * H_q, NUM_SPLITS)
        out_rot_ptr,  # (B * H_q, D)
        NUM_SPLITS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Log-sum-exp reduction across NUM_SPLITS (1 program per head)."""
        bh_q = tl.program_id(0)
        s_offs = tl.arange(0, NUM_SPLITS)
        d_offs = tl.arange(0, BLOCK_D)

        ms = tl.load(mid_m_ptr + bh_q * NUM_SPLITS + s_offs).to(tl.float32)
        ls = tl.load(mid_l_ptr + bh_q * NUM_SPLITS + s_offs).to(tl.float32)
        m_max = tl.max(ms, axis=0)
        w = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
        l_tot = tl.sum(ls * w, axis=0)

        os = tl.load(
            mid_o_ptr + (bh_q * NUM_SPLITS + s_offs[:, None]) * BLOCK_D + d_offs[None, :]
        ).to(tl.float32)
        out = tl.sum(os * w[:, None], axis=0) / tl.maximum(l_tot, 1e-12)
        tl.store(out_rot_ptr + bh_q * BLOCK_D + d_offs, out)


def pinforge_flash_decode(
    q: torch.Tensor,
    packed_k: PackedQuasiQuantTensor,
    packed_v: PackedQuasiQuantTensor,
    *,
    sm_scale: float | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Single-token decode attention directly on packed uint8 PinForge-QuasiQuant K/V."""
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
        raise ValueError(
            f"Fused flash decode supports matching 2-bit or 4-bit K/V, got K={packed_k.bits}, V={packed_v.bits}"
        )

    gqa_groups = h_q // h_kv
    scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)
    dev_key = _device_key(q.device)
    plan_k = get_torch_fwht_plan(d, packed_k.rounds, packed_k.seed, dev_key)
    plan_v = get_torch_fwht_plan(d, packed_v.rounds, packed_v.seed, dev_key)
    assert plan_k.ortho_fwd is not None and plan_v.ortho_inv is not None

    q_f32 = q.reshape(bsz * h_q, d).to(torch.float32)
    q_rot = torch.matmul(q_f32, plan_k.ortho_fwd).contiguous()

    has_mu = packed_k.channel_mean is not None
    if has_mu:
        assert packed_k.channel_mean is not None
        mu_f32 = packed_k.channel_mean.reshape(bsz, h_kv, d).to(torch.float32)
        mu_exp = (
            mu_f32.repeat_interleave(gqa_groups, dim=1).reshape(bsz * h_q, d)
            if gqa_groups > 1
            else mu_f32.reshape(bsz * h_q, d)
        )
        q_mu_bias = (torch.sum(q_f32 * mu_exp, dim=-1) * scale).contiguous()
    else:
        q_mu_bias = torch.empty((bsz * h_q,), device=q.device, dtype=torch.float32)

    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    c_k, _ = get_lloyd_max_torch(packed_k.bits, packed_k.beta, dev_key)
    c_v, _ = get_lloyd_max_torch(packed_v.bits, packed_v.beta, dev_key)
    k_cent = (c_k.to(torch.float32) * inv_sqrt_d).contiguous()
    v_cent = (c_v.to(torch.float32) * inv_sqrt_d).contiguous()

    if use_triton and TRITON_FLASH_AVAILABLE and q.is_cuda:
        n_q = bsz * h_q
        num_splits = 32 if t_len >= 4096 else (8 if t_len >= 512 else 1)
        block_t = 64
        mid_o = torch.empty((n_q, num_splits, d), device=q.device, dtype=torch.float32)
        mid_m = torch.empty((n_q, num_splits), device=q.device, dtype=torch.float32)
        mid_l = torch.empty((n_q, num_splits), device=q.device, dtype=torch.float32)
        out_rot = torch.empty((n_q, d), device=q.device, dtype=torch.float32)

        k_p = packed_k.packed.contiguous()
        k_s = packed_k.scale.squeeze(-1).contiguous()
        v_p = packed_v.packed.contiguous()
        v_s = packed_v.scale.squeeze(-1).contiguous()

        if packed_k.bits == 2:
            kc = [float(x) for x in k_cent.tolist()]
            vc = [float(x) for x in v_cent.tolist()]
            _pinforge_flash_decode_2bit_splitk_kernel[(n_q, num_splits)](
                q_rot,
                q_mu_bias,
                k_p,
                k_s,
                v_p,
                v_s,
                kc[0],
                kc[1],
                kc[2],
                kc[3],
                vc[0],
                vc[1],
                vc[2],
                vc[3],
                mid_o,
                mid_m,
                mid_l,
                t_len,
                GQA_GROUPS=gqa_groups,
                SM_SCALE=scale,
                HAS_MU=has_mu,
                NUM_SPLITS=num_splits,
                BLOCK_T=block_t,
                BLOCK_D=d,
                PACKED_D=d // 4,
                num_warps=4,
            )
        else:
            _pinforge_flash_decode_4bit_splitk_kernel[(n_q, num_splits)](
                q_rot,
                q_mu_bias,
                k_p,
                k_s,
                v_p,
                v_s,
                k_cent,
                v_cent,
                mid_o,
                mid_m,
                mid_l,
                t_len,
                GQA_GROUPS=gqa_groups,
                SM_SCALE=scale,
                HAS_MU=has_mu,
                NUM_SPLITS=num_splits,
                BLOCK_T=block_t,
                BLOCK_D=d,
                PACKED_D=d // 2,
                num_warps=4,
            )

        if num_splits == 1:
            out_rot = mid_o[:, 0, :] / torch.clamp(mid_l[:, 0:1], min=1e-12)
        else:
            _pinforge_splitk_reduce_kernel[(n_q,)](
                mid_o,
                mid_m,
                mid_l,
                out_rot,
                NUM_SPLITS=num_splits,
                BLOCK_D=d,
                num_warps=2,
            )
        return torch.matmul(out_rot, plan_v.ortho_inv).to(q.dtype).view(bsz, h_q, 1, d)

    # Exact PyTorch rotated-domain reference (CPU / MPS / parity test)
    codes_per_byte = 8 // packed_k.bits
    mask_val = (1 << packed_k.bits) - 1
    shifts = torch.arange(codes_per_byte, device=q.device, dtype=torch.int32) * packed_k.bits

    def _unpack_z(pq: PackedQuasiQuantTensor, cent: torch.Tensor) -> torch.Tensor:
        raw = pq.packed.to(torch.int32)
        codes = ((raw.unsqueeze(-1) >> shifts) & mask_val).reshape(bsz, h_kv, t_len, d)
        return cent[codes] * pq.scale.to(torch.float32)

    z_k = _unpack_z(packed_k, k_cent)
    z_v = _unpack_z(packed_v, v_cent)
    if gqa_groups > 1:
        z_k = z_k.repeat_interleave(gqa_groups, dim=1)
        z_v = z_v.repeat_interleave(gqa_groups, dim=1)

    q_rot_4d = q_rot.view(bsz, h_q, 1, d) * scale
    scores = torch.matmul(q_rot_4d, z_k.transpose(-1, -2)).squeeze(-2)
    if has_mu:
        scores = scores + q_mu_bias.view(bsz, h_q, 1)
    probs = torch.softmax(scores, dim=-1).unsqueeze(-2)
    out_rot = torch.matmul(probs, z_v).reshape(bsz * h_q, d)
    return torch.matmul(out_rot, plan_v.ortho_inv).to(q.dtype).view(bsz, h_q, 1, d)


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
    """Benchmark Split-K Fused FlashDecoding vs BF16 SDPA AND v1.3 Materialize+SDPA."""
    from pinforge.kernels.quasiquant_torch import quasiquant_decode, quasiquant_encode
    from pinforge.kernels.triton_quasiquant import TRITON_AVAILABLE, quasiquant_decode_triton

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

                def _v13_mat_sdpa(
                    p_k: PackedQuasiQuantTensor = pk, p_v: PackedQuasiQuantTensor = pv
                ) -> torch.Tensor:
                    if TRITON_AVAILABLE and q.is_cuda:
                        kd = quasiquant_decode_triton(p_k, out_dtype=dtype)
                        vd = quasiquant_decode_triton(p_v, out_dtype=dtype)
                    else:
                        kd = quasiquant_decode(p_k, out_dtype=dtype)
                        vd = quasiquant_decode(p_v, out_dtype=dtype)
                    return torch.nn.functional.scaled_dot_product_attention(
                        q, kd, vd, enable_gqa=(num_q_heads != num_kv_heads)
                    )

                ref_out = _v13_mat_sdpa()
                fused_out = pinforge_flash_decode(q, pk, pv, use_triton=True)
                max_abs_err = float((ref_out.float() - fused_out.float()).abs().max().item())
                cos_sim = float(
                    torch.nn.functional.cosine_similarity(
                        ref_out.float().reshape(-1), fused_out.float().reshape(-1), dim=0
                    ).item()
                )

                for _ in range(warmup):
                    _v13_mat_sdpa()
                _sync()
                tm0 = time.perf_counter()
                for _ in range(iters):
                    _v13_mat_sdpa()
                _sync()
                mat_sdpa_ms = (time.perf_counter() - tm0) * 1000.0 / float(iters)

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
                        "v13_materialize_sdpa_ms": mat_sdpa_ms,
                        "pinforge_flash_decode_ms": fused_ms,
                        "speedup_vs_v13_materialize": mat_sdpa_ms / max(fused_ms, 1e-9),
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
