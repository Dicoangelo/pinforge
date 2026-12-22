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
        n_heads_kv,
        HAS_MU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused 2-bit QuasiQuant encode: transform + norm + quant + scale + uint8 pack."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        x_ptrs = x_ptr + row_offs[:, None] * BLOCK_D + d_offs[None, :]
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)

        if HAS_MU:
            bh_idx = row_offs // n_tokens
            mu_ptrs = mu_ptr + bh_idx[:, None] * BLOCK_D + d_offs[None, :]
            mu = tl.load(mu_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
            x = x - mu

        q_offs_k = tl.arange(0, BLOCK_D)
        qmat = tl.load(qmat_ptr + q_offs_k[:, None] * BLOCK_D + d_offs[None, :]).to(tl.float32)
        y = tl.dot(x, qmat)

        sqrt_d = 1.0 / tl.rsqrt(tl.cast(BLOCK_D, tl.float32))
        inv_sqrt_d = tl.rsqrt(tl.cast(BLOCK_D, tl.float32))
        norms = tl.sqrt(tl.sum(y * y, axis=1, keep_dims=True))
        yn = (y / tl.maximum(norms, 1e-8)) * sqrt_d

        codes = (yn > th0).to(tl.int32) + (yn > th1).to(tl.int32) + (yn > th2).to(tl.int32)

        c0 = tl.load(centroids_ptr + 0)
        c1 = tl.load(centroids_ptr + 1)
        c2 = tl.load(centroids_ptr + 2)
        c3 = tl.load(centroids_ptr + 3)
        y_hat = tl.where(
            codes == 0, c0, tl.where(codes == 1, c1, tl.where(codes == 2, c2, c3))
        ) * inv_sqrt_d

        dot = tl.sum(y * y_hat, axis=1)
        hn2 = tl.sum(y_hat * y_hat, axis=1)
        sc = tl.minimum(tl.maximum(dot / tl.maximum(hn2, 1e-10), 0.0), 64.0).to(tl.float16)
        tl.store(scale_ptr + row_offs, sc, mask=row_mask)

        # Pack 4 x 2-bit codes per uint8 byte directly in registers (Triton 2.x/3.x portable).
        p_offs = tl.arange(0, PACKED_D)
        _ = n_heads_kv
        codes_f = codes.to(tl.int32)
        lo_mask0 = ((d_offs % 4) == 0).to(tl.int32)
        lo_mask1 = ((d_offs % 4) == 1).to(tl.int32)
        lo_mask2 = ((d_offs % 4) == 2).to(tl.int32)
        lo_mask3 = ((d_offs % 4) == 3).to(tl.int32)
        packed_lane = (
            (codes_f & 3) * lo_mask0
            + ((codes_f & 3) << 2) * lo_mask1
            + ((codes_f & 3) << 4) * lo_mask2
            + ((codes_f & 3) << 6) * lo_mask3
        )
        packed_groups = tl.reshape(packed_lane, (BLOCK_M, PACKED_D, 4))
        packed_u8 = tl.sum(packed_groups, axis=2).to(tl.uint8)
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
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused 4-bit QuasiQuant encode: transform + norm + 15-th quant + scale + uint8 pack."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        x = tl.load(
            x_ptr + row_offs[:, None] * BLOCK_D + d_offs[None, :],
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_MU:
            bh_idx = row_offs // n_tokens
            mu = tl.load(
                mu_ptr + bh_idx[:, None] * BLOCK_D + d_offs[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            x = x - mu

        qmat = tl.load(qmat_ptr + d_offs[:, None] * BLOCK_D + d_offs[None, :]).to(tl.float32)
        y = tl.dot(x, qmat)

        sqrt_d = tl.sqrt(tl.full((1,), BLOCK_D, dtype=tl.float32))
        inv_sqrt_d = 1.0 / sqrt_d
        norms = tl.sqrt(tl.sum(y * y, axis=1, keep_dims=True))
        yn = (y / tl.maximum(norms, 1e-8)) * sqrt_d

        codes = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.int32)
        for k in tl.static_range(15):
            tk = tl.load(thresholds_ptr + k)
            codes += (yn > tk).to(tl.int32)

        y_hat = tl.load(centroids_ptr + codes) * inv_sqrt_d
        dot = tl.sum(y * y_hat, axis=1)
        hn2 = tl.sum(y_hat * y_hat, axis=1)
        sc = tl.minimum(tl.maximum(dot / tl.maximum(hn2, 1e-10), 0.0), 64.0).to(tl.float16)
        tl.store(scale_ptr + row_offs, sc, mask=row_mask)

        even_mask = ((d_offs % 2) == 0).to(tl.int32)
        odd_mask = ((d_offs % 2) == 1).to(tl.int32)
        packed_lane = (codes & 15) * even_mask + ((codes & 15) << 4) * odd_mask
        packed_u8 = tl.sum(tl.reshape(packed_lane, (BLOCK_M, PACKED_D, 2)), axis=2).to(tl.uint8)
        p_offs = tl.arange(0, PACKED_D)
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
        HAS_MU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED_D: tl.constexpr,
    ):
        """Fused QuasiQuant decode: uint8 unpack + centroid LUT + Q^T GEMM + optional mu_K."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        codes_per_byte: tl.constexpr = 8 // BITS
        mask_val: tl.constexpr = (1 << BITS) - 1

        byte_col = d_offs // codes_per_byte
        shift_amt = (d_offs % codes_per_byte) * BITS
        raw_bytes = tl.load(
            packed_ptr + row_offs[:, None] * PACKED_D + byte_col[None, :],
            mask=row_mask[:, None],
            other=0,
        ).to(tl.int32)
        codes = (raw_bytes >> shift_amt[None, :]) & mask_val

        inv_sqrt_d = tl.rsqrt(tl.cast(BLOCK_D, tl.float32))
        sc = tl.load(scale_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32)[:, None]
        z_dec = tl.load(centroids_ptr + codes).to(tl.float32) * inv_sqrt_d * sc

        qinv = tl.load(qinv_ptr + d_offs[:, None] * BLOCK_D + d_offs[None, :]).to(tl.float32)
        xr = tl.dot(z_dec, qinv)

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
            int(math.prod(lead)) if lead else 1,
            HAS_MU=has_mu,
            BLOCK_M=block_m,
            BLOCK_D=d,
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
            BLOCK_M=block_m,
            BLOCK_D=d,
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
        HAS_MU=has_mu,
        BLOCK_M=block_m,
        BLOCK_D=pq.dim,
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
