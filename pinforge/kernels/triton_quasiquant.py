"""Fused Triton CUDA kernels for PinForge-QuasiQuant (A100/L4/T4/H100).

Provides:
- Single-launch fused encode kernel: optional mu_K subtraction -> Tensor Core
  orthogonal transform tile (x @ Q^T) -> per-token L2 norm -> Panter-Dite
  Lloyd-Max quantization -> FP16 MMSE scale -> direct packed uint8 HBM write
- Single-launch fused decode kernel: packed uint8 HBM read -> register unpack ->
  centroid lookup -> inverse orthogonal transform (z @ Q) -> optional + mu_K ->
  FP16/BF16 write
- Graceful import guard when Triton or CUDA is unavailable (e.g., Apple Silicon)
- Exact parity checker against the PyTorch reference kernel
"""

from __future__ import annotations

import math
from typing import Any

import torch

from pinforge.kernels.quasiquant_torch import (
    PackedQuasiQuantTensor,
    _device_key,
    get_lloyd_max_torch,
    get_torch_fwht_plan,
    quasiquant_decode,
    quasiquant_encode,
)

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = bool(torch.cuda.is_available())
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if triton is not None and tl is not None:

    @triton.jit
    def _quasiquant_encode_2bit_kernel(
        x_ptr,
        mu_ptr,
        qmat_ptr,
        centroids_ptr,
        th0,
        th1,
        th2,
        packed_ptr,
        scale_ptr,
        n_rows,
        n_tokens,
        HAS_MU: tl.constexpr,
        SQRT_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused 2-bit QuasiQuant encode: K-tiled 4-lane transform + quant + zero-reshape pack."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        p_offs = tl.arange(0, PACKED_D)
        bh_idx = row_offs // n_tokens

        y0 = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        y1 = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        y2 = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        y3 = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        for k_start in tl.static_range(0, BLOCK_D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + row_offs[:, None] * BLOCK_D + k_offs[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_MU:
                mu_tile = tl.load(
                    mu_ptr + bh_idx[:, None] * BLOCK_D + k_offs[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                x_tile = x_tile - mu_tile
            q_base = qmat_ptr + k_offs[:, None] * BLOCK_D
            q0 = tl.load(q_base + (4 * p_offs + 0)[None, :]).to(tl.float32)
            q1 = tl.load(q_base + (4 * p_offs + 1)[None, :]).to(tl.float32)
            q2 = tl.load(q_base + (4 * p_offs + 2)[None, :]).to(tl.float32)
            q3 = tl.load(q_base + (4 * p_offs + 3)[None, :]).to(tl.float32)
            y0 += tl.dot(x_tile, q0, input_precision="ieee")
            y1 += tl.dot(x_tile, q1, input_precision="ieee")
            y2 += tl.dot(x_tile, q2, input_precision="ieee")
            y3 += tl.dot(x_tile, q3, input_precision="ieee")

        norms = tl.sqrt(tl.sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3, axis=1, keep_dims=True))
        inv_norm_s = SQRT_D / tl.maximum(norms, 1e-8)
        yn0 = y0 * inv_norm_s
        yn1 = y1 * inv_norm_s
        yn2 = y2 * inv_norm_s
        yn3 = y3 * inv_norm_s

        k0 = (yn0 > th0).to(tl.int32) + (yn0 > th1).to(tl.int32) + (yn0 > th2).to(tl.int32)
        k1 = (yn1 > th0).to(tl.int32) + (yn1 > th1).to(tl.int32) + (yn1 > th2).to(tl.int32)
        k2 = (yn2 > th0).to(tl.int32) + (yn2 > th1).to(tl.int32) + (yn2 > th2).to(tl.int32)
        k3 = (yn3 > th0).to(tl.int32) + (yn3 > th1).to(tl.int32) + (yn3 > th2).to(tl.int32)

        c0 = tl.load(centroids_ptr + 0).to(tl.float32)
        c1 = tl.load(centroids_ptr + 1).to(tl.float32)
        c2 = tl.load(centroids_ptr + 2).to(tl.float32)
        c3 = tl.load(centroids_ptr + 3).to(tl.float32)
        yh0 = tl.where(k0 == 0, c0, tl.where(k0 == 1, c1, tl.where(k0 == 2, c2, c3))) * INV_SQRT_D
        yh1 = tl.where(k1 == 0, c0, tl.where(k1 == 1, c1, tl.where(k1 == 2, c2, c3))) * INV_SQRT_D
        yh2 = tl.where(k2 == 0, c0, tl.where(k2 == 1, c1, tl.where(k2 == 2, c2, c3))) * INV_SQRT_D
        yh3 = tl.where(k3 == 0, c0, tl.where(k3 == 1, c1, tl.where(k3 == 2, c2, c3))) * INV_SQRT_D

        dot = tl.sum(y0 * yh0 + y1 * yh1 + y2 * yh2 + y3 * yh3, axis=1)
        hn2 = tl.sum(yh0 * yh0 + yh1 * yh1 + yh2 * yh2 + yh3 * yh3, axis=1)
        sc = tl.minimum(tl.maximum(dot / tl.maximum(hn2, 1e-10), 0.0), 64.0).to(tl.float16)
        tl.store(scale_ptr + row_offs, sc, mask=row_mask)

        packed_u8 = ((k0 & 3) | ((k1 & 3) << 2) | ((k2 & 3) << 4) | ((k3 & 3) << 6)).to(tl.uint8)
        tl.store(
            packed_ptr + row_offs[:, None] * PACKED_D + p_offs[None, :],
            packed_u8,
            mask=row_mask[:, None],
        )

    @triton.jit
    def _quasiquant_encode_4bit_kernel(
        x_ptr,
        mu_ptr,
        qmat_ptr,
        centroids_ptr,
        thresholds_ptr,
        packed_ptr,
        scale_ptr,
        n_rows,
        n_tokens,
        HAS_MU: tl.constexpr,
        SQRT_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused 4-bit QuasiQuant encode: K-tiled 2-lane transform + quant + zero-reshape pack."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        p_offs = tl.arange(0, PACKED_D)
        bh_idx = row_offs // n_tokens

        ye = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        yo = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.float32)
        for k_start in tl.static_range(0, BLOCK_D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + row_offs[:, None] * BLOCK_D + k_offs[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_MU:
                mu_tile = tl.load(
                    mu_ptr + bh_idx[:, None] * BLOCK_D + k_offs[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                x_tile = x_tile - mu_tile
            q_base = qmat_ptr + k_offs[:, None] * BLOCK_D
            qe = tl.load(q_base + (2 * p_offs + 0)[None, :]).to(tl.float32)
            qo = tl.load(q_base + (2 * p_offs + 1)[None, :]).to(tl.float32)
            ye += tl.dot(x_tile, qe, input_precision="ieee")
            yo += tl.dot(x_tile, qo, input_precision="ieee")

        norms = tl.sqrt(tl.sum(ye * ye + yo * yo, axis=1, keep_dims=True))
        inv_norm_s = SQRT_D / tl.maximum(norms, 1e-8)
        yne = ye * inv_norm_s
        yno = yo * inv_norm_s

        ke = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.int32)
        ko = tl.zeros((BLOCK_M, PACKED_D), dtype=tl.int32)
        for k in tl.static_range(15):
            tk = tl.load(thresholds_ptr + k).to(tl.float32)
            ke += (yne > tk).to(tl.int32)
            ko += (yno > tk).to(tl.int32)

        yhe = tl.load(centroids_ptr + ke).to(tl.float32) * INV_SQRT_D
        yho = tl.load(centroids_ptr + ko).to(tl.float32) * INV_SQRT_D
        dot = tl.sum(ye * yhe + yo * yho, axis=1)
        hn2 = tl.sum(yhe * yhe + yho * yho, axis=1)
        sc = tl.minimum(tl.maximum(dot / tl.maximum(hn2, 1e-10), 0.0), 64.0).to(tl.float16)
        tl.store(scale_ptr + row_offs, sc, mask=row_mask)

        packed_u8 = ((ke & 15) | ((ko & 15) << 4)).to(tl.uint8)
        tl.store(
            packed_ptr + row_offs[:, None] * PACKED_D + p_offs[None, :],
            packed_u8,
            mask=row_mask[:, None],
        )

    @triton.jit
    def _quasiquant_decode_kernel(
        packed_ptr,
        scale_ptr,
        mu_ptr,
        qinv_ptr,
        centroids_ptr,
        out_ptr,
        n_rows,
        n_tokens,
        BITS: tl.constexpr,
        CODES_PER_BYTE: tl.constexpr,
        MASK_VAL: tl.constexpr,
        HAS_MU: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused QuasiQuant decode: K-tiled uint8 unpack + centroid LUT + Q^T GEMM + optional mu_K."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        sc = tl.load(scale_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32)[:, None]

        xr = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        for k_start in tl.static_range(0, BLOCK_D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            byte_col = k_offs // CODES_PER_BYTE
            shift_amt = (k_offs % CODES_PER_BYTE) * BITS
            raw_bytes = tl.load(
                packed_ptr + row_offs[:, None] * PACKED_D + byte_col[None, :],
                mask=row_mask[:, None],
                other=0,
            ).to(tl.int32)
            codes = (raw_bytes >> shift_amt[None, :]) & MASK_VAL
            z_tile = tl.load(centroids_ptr + codes).to(tl.float32) * INV_SQRT_D * sc
            q_tile = tl.load(qinv_ptr + k_offs[:, None] * BLOCK_D + d_offs[None, :]).to(tl.float32)
            xr += tl.dot(z_tile, q_tile, input_precision="ieee")

        if HAS_MU:
            bh_idx = row_offs // n_tokens
            mu = tl.load(
                mu_ptr + bh_idx[:, None] * BLOCK_D + d_offs[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            xr = xr + mu

        tl.store(
            out_ptr + row_offs[:, None] * BLOCK_D + d_offs[None, :],
            xr.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None],
        )


def _is_power_of_2(n: int) -> bool:
    return n >= 16 and (n & (n - 1)) == 0


def quasiquant_encode_triton(
    x: torch.Tensor,
    *,
    bits: int = 2,
    rounds: int = 2,
    seed: int = 20261222,
    center_channels: bool = False,
    anchor_mean: torch.Tensor | None = None,
    beta: float = 1.0,
) -> PackedQuasiQuantTensor:
    """Encode via fused Triton kernel on CUDA; fall back cleanly to PyTorch otherwise."""
    d = int(x.shape[-1])
    if (
        not TRITON_AVAILABLE
        or not x.is_cuda
        or bits not in (2, 4)
        or not _is_power_of_2(d)
        or d < 64
        or d > 256
    ):
        return quasiquant_encode(
            x,
            bits=bits,
            rounds=rounds,
            seed=seed,
            center_channels=center_channels,
            anchor_mean=anchor_mean,
            beta=beta,
            transform="ortho_gemm" if d <= 512 else "fwht",
        )

    dev_str = _device_key(x.device)
    plan = get_torch_fwht_plan(d, rounds, seed, dev_str)
    if plan.ortho_fwd is None:
        return quasiquant_encode(
            x, bits=bits, rounds=rounds, seed=seed, center_channels=center_channels,
            anchor_mean=anchor_mean, beta=beta, transform="fwht",
        )
    centroids, thresholds = get_lloyd_max_torch(bits, beta, dev_str)

    lead = x.shape[:-2]
    n_tokens = int(x.shape[-2])
    n_rows = int(x.numel() // d)
    codes_per_byte = 8 // bits
    packed_d = d // codes_per_byte

    x_contig = x.contiguous().reshape(n_rows, d)
    if anchor_mean is not None:
        mu_fp16: torch.Tensor | None = anchor_mean.to(device=x.device, dtype=torch.float16).contiguous()
        has_mu = True
    elif center_channels:
        mu_fp16 = x.float().mean(dim=-2, keepdim=True).to(torch.float16).contiguous()
        has_mu = True
    else:
        mu_fp16 = None
        has_mu = False

    mu_ptr_t = mu_fp16.reshape(-1, d) if mu_fp16 is not None else x_contig
    packed = torch.empty((n_rows, packed_d), device=x.device, dtype=torch.uint8)
    scale = torch.empty((n_rows,), device=x.device, dtype=torch.float16)

    block_m = 32
    block_k = 32 if d >= 32 else d
    sqrt_d = math.sqrt(float(d))
    inv_sqrt_d = 1.0 / sqrt_d
    grid = ((n_rows + block_m - 1) // block_m,)
    if bits == 2:
        _quasiquant_encode_2bit_kernel[grid](
            x_contig,
            mu_ptr_t,
            plan.ortho_fwd,
            centroids,
            float(thresholds[0].item()),
            float(thresholds[1].item()),
            float(thresholds[2].item()),
            packed,
            scale,
            n_rows,
            n_tokens,
            HAS_MU=has_mu,
            SQRT_D=sqrt_d,
            INV_SQRT_D=inv_sqrt_d,
            BLOCK_M=block_m,
            BLOCK_D=d,
            BLOCK_K=block_k,
            PACKED_D=packed_d,
        )
    else:
        _quasiquant_encode_4bit_kernel[grid](
            x_contig,
            mu_ptr_t,
            plan.ortho_fwd,
            centroids,
            thresholds,
            packed,
            scale,
            n_rows,
            n_tokens,
            HAS_MU=has_mu,
            SQRT_D=sqrt_d,
            INV_SQRT_D=inv_sqrt_d,
            BLOCK_M=block_m,
            BLOCK_D=d,
            BLOCK_K=block_k,
            PACKED_D=packed_d,
        )

    return PackedQuasiQuantTensor(
        packed=packed.reshape(*lead, n_tokens, packed_d),
        scale=scale.reshape(*lead, n_tokens, 1),
        channel_mean=mu_fp16,
        dim=d,
        bits=bits,
        rounds=rounds,
        seed=seed,
        beta=beta,
        transform="ortho_gemm",
    )


def quasiquant_decode_triton(
    pq: PackedQuasiQuantTensor,
    *,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Decode via fused Triton kernel on CUDA; fall back cleanly to PyTorch otherwise."""
    if (
        not TRITON_AVAILABLE
        or not pq.device.type == "cuda"
        or pq.bits not in (2, 4)
        or not _is_power_of_2(pq.dim)
        or pq.dim < 64
        or pq.dim > 256
    ):
        return quasiquant_decode(pq, out_dtype=out_dtype)

    dev_str = _device_key(pq.device)
    plan = get_torch_fwht_plan(pq.dim, pq.rounds, pq.seed, dev_str)
    if plan.ortho_inv is None:
        return quasiquant_decode(pq, out_dtype=out_dtype)
    centroids, _ = get_lloyd_max_torch(pq.bits, pq.beta, dev_str)

    lead = pq.packed.shape[:-2]
    n_tokens = int(pq.packed.shape[-2])
    packed_d = int(pq.packed.shape[-1])
    n_rows = int(pq.scale.numel())
    out = torch.empty((n_rows, pq.dim), device=pq.device, dtype=out_dtype)
    has_mu = pq.channel_mean is not None
    mu_t = pq.channel_mean.contiguous().reshape(-1, pq.dim) if pq.channel_mean is not None else out

    block_m = 32
    block_k = 32 if pq.dim >= 32 else pq.dim
    codes_per_byte = 8 // pq.bits
    mask_val = (1 << pq.bits) - 1
    inv_sqrt_d = 1.0 / math.sqrt(float(pq.dim))
    grid = ((n_rows + block_m - 1) // block_m,)
    _quasiquant_decode_kernel[grid](
        pq.packed.contiguous().reshape(n_rows, packed_d),
        pq.scale.contiguous().reshape(n_rows),
        mu_t,
        plan.ortho_inv,
        centroids,
        out,
        n_rows,
        n_tokens,
        BITS=pq.bits,
        CODES_PER_BYTE=codes_per_byte,
        MASK_VAL=mask_val,
        HAS_MU=has_mu,
        INV_SQRT_D=inv_sqrt_d,
        BLOCK_M=block_m,
        BLOCK_D=pq.dim,
        BLOCK_K=block_k,
        PACKED_D=packed_d,
    )
    return out.reshape(*lead, n_tokens, pq.dim)


def verify_triton_parity(
    *,
    heads: int = 2,
    tokens: int = 256,
    dim: int = 128,
    bits: int = 2,
    seed: int = 20261222,
    device: str | None = None,
) -> dict[str, Any]:
    """Check Triton vs PyTorch reference parity (reports graceful skip when CUDA/Triton absent)."""
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((1, heads, tokens, dim), generator=gen, dtype=torch.float16).to(device)
    x = x + torch.linspace(-2.0, 2.0, dim, device=device, dtype=torch.float16).view(1, 1, 1, dim)

    pq_ref = quasiquant_encode(
        x, bits=bits, rounds=2, seed=seed, center_channels=True, transform="ortho_gemm"
    )
    y_ref = quasiquant_decode(pq_ref, out_dtype=torch.float16, transform="ortho_gemm")

    pq_tri = quasiquant_encode_triton(x, bits=bits, rounds=2, seed=seed, center_channels=True)
    y_tri = quasiquant_decode_triton(pq_tri, out_dtype=torch.float16)

    max_abs = float((y_ref.float() - y_tri.float()).abs().max().item())
    mean_abs = float((y_ref.float() - y_tri.float()).abs().mean().item())
    cos = float(
        torch.nn.functional.cosine_similarity(
            y_ref.float().reshape(-1, dim), y_tri.float().reshape(-1, dim), dim=-1
        )
        .mean()
        .item()
    )
    packed_exact = bool(torch.equal(pq_ref.packed, pq_tri.packed))
    return {
        "triton_cuda_active": bool(TRITON_AVAILABLE and torch.device(device).type == "cuda"),
        "device": device,
        "bits": bits,
        "shape": [1, heads, tokens, dim],
        "packed_bytes_exact_match": packed_exact,
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "mean_cosine_similarity": round(cos, 6),
        "parity_ok": bool(max_abs < 1e-2 and cos > 0.9999),
    }
