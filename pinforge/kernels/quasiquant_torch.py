"""GPU-native vectorized PyTorch (MPS/CUDA/CPU) PinForge-QuasiQuant kernel.

Eliminates all NumPy CPU round-trips during forward/generate by executing:
1. Optional prompt-local per-channel Key DC centering mu_K (FP16, 2 B/head/ch)
2. Deterministic 2-round staggered Walsh-Hadamard transform (exact O(d log d)
   butterfly reshapes OR fused orthogonal matrix GEMM for small power-of-2 d)
3. Per-token L2 norm separation and Panter-Dite Gaussian Lloyd-Max quantization
4. Exact FP16 MMSE optimal rescaling (2 B/head/tok)
5. True bit-packed uint8 storage (4 x 2-bit, 2 x 4-bit, or 8 x 1-bit codes/byte)

All bitwise packing, butterfly transforms, centroid lookups, and norm/scale
computations run directly on the input tensor's device (MPS, CUDA, or CPU) with
zero Python loops over tokens, heads, or layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from pinforge.missions.vector_quant import FWHTPlan, _power2_segments, lloyd_max_gaussian


def _fwht_ortho_pow2_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard butterfly along dim=-1 (power-of-2)."""
    d_seg = int(x.shape[-1])
    if d_seg <= 1:
        return x
    lead = x.shape[:-1]
    y = x
    h = 1
    while h < d_seg:
        yr = y.reshape(*lead, d_seg // (2 * h), 2, h)
        a = yr[..., 0, :]
        b = yr[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*lead, d_seg)
        h *= 2
    return y * (d_seg**-0.5)


def _device_key(device: torch.device | str) -> str:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return "cuda:0"
    return str(dev)


@dataclass(frozen=True)
class TorchFWHTPlan:
    """Cached device-resident deterministic orthogonal FWHT plan."""

    dim: int
    rounds: int
    seed: int
    device: torch.device
    signs: tuple[torch.Tensor, ...]
    perms: tuple[torch.Tensor | None, ...]
    inv_perms: tuple[torch.Tensor | None, ...]
    segments: tuple[tuple[int, int], ...]
    ortho_fwd: torch.Tensor | None  # (D, D) fp32 such that x @ ortho_fwd == forward(x)
    ortho_inv: torch.Tensor | None  # (D, D) fp32 such that y @ ortho_inv == inverse(y)
    ortho_fwd_fp16: torch.Tensor | None
    ortho_inv_fp16: torch.Tensor | None

    def forward(self, x: torch.Tensor, *, transform: str = "fwht") -> torch.Tensor:
        """Apply orthogonal Q x along dim=-1 without CPU transfers."""
        if self.rounds <= 0:
            return x.float()
        if transform == "ortho_gemm" and self.ortho_fwd is not None:
            return torch.matmul(x.float(), self.ortho_fwd)
        if transform == "ortho_gemm_fp16" and self.ortho_fwd_fp16 is not None:
            return torch.matmul(x.to(torch.float16), self.ortho_fwd_fp16).float()
        if transform == "auto" and self.ortho_fwd is not None and self.dim <= 256:
            return torch.matmul(x.float(), self.ortho_fwd)

        y = x.float()
        single_pow2 = len(self.segments) == 1 and self.segments[0] == (0, self.dim)
        for r in range(self.rounds):
            y = y * self.signs[r]
            p = self.perms[r]
            if p is not None:
                y = y.index_select(-1, p)
            if single_pow2:
                y = _fwht_ortho_pow2_torch(y)
            else:
                parts: list[torch.Tensor] = []
                for a, b in self.segments:
                    seg = y[..., a:b]
                    parts.append(_fwht_ortho_pow2_torch(seg) if b - a > 1 else seg)
                y = torch.cat(parts, dim=-1)
        return y

    def inverse(self, y: torch.Tensor, *, transform: str = "fwht") -> torch.Tensor:
        """Apply exact orthogonal Q^T y along dim=-1 without CPU transfers."""
        if self.rounds <= 0:
            return y.float()
        if transform == "ortho_gemm" and self.ortho_inv is not None:
            return torch.matmul(y.float(), self.ortho_inv)
        if transform == "ortho_gemm_fp16" and self.ortho_inv_fp16 is not None:
            return torch.matmul(y.to(torch.float16), self.ortho_inv_fp16).float()
        if transform == "auto" and self.ortho_inv is not None and self.dim <= 256:
            return torch.matmul(y.float(), self.ortho_inv)

        x = y.float()
        single_pow2 = len(self.segments) == 1 and self.segments[0] == (0, self.dim)
        for r in range(self.rounds - 1, -1, -1):
            if single_pow2:
                x = _fwht_ortho_pow2_torch(x)
            else:
                parts: list[torch.Tensor] = []
                for a, b in self.segments:
                    seg = x[..., a:b]
                    parts.append(_fwht_ortho_pow2_torch(seg) if b - a > 1 else seg)
                x = torch.cat(parts, dim=-1)
            ip = self.inv_perms[r]
            if ip is not None:
                x = x.index_select(-1, ip)
            x = x * self.signs[r]
        return x


@lru_cache(maxsize=256)
def get_torch_fwht_plan(dim: int, rounds: int, seed: int, device_str: str) -> TorchFWHTPlan:
    """Build and cache a device-resident FWHT plan matching vector_quant.FWHTPlan."""
    dev = torch.device(device_str)
    if rounds <= 0 or dim < 2:
        return TorchFWHTPlan(
            dim=dim,
            rounds=0,
            seed=seed,
            device=dev,
            signs=(),
            perms=(),
            inv_perms=(),
            segments=(),
            ortho_fwd=None,
            ortho_inv=None,
            ortho_fwd_fp16=None,
            ortho_inv_fp16=None,
        )

    np_plan = FWHTPlan.build(dim, rounds, seed)
    signs = tuple(torch.from_numpy(s.copy()).to(device=dev, dtype=torch.float32) for s in np_plan.signs)
    perms = tuple(
        torch.from_numpy(p.astype(np.int64, copy=True)).to(device=dev) if p is not None else None
        for p in np_plan.perms
    )
    inv_perms = tuple(
        torch.from_numpy(ip.astype(np.int64, copy=True)).to(device=dev) if ip is not None else None
        for ip in np_plan.inv_perms
    )
    segments = tuple(_power2_segments(dim))

    ortho_fwd: torch.Tensor | None = None
    ortho_inv: torch.Tensor | None = None
    ortho_fwd_fp16: torch.Tensor | None = None
    ortho_inv_fp16: torch.Tensor | None = None
    if dim <= 512:
        # Materialize the exact orthogonal operator Q in row-vector convention once at plan init.
        eye = np.eye(dim, dtype=np.float32)
        q_fwd_np = np.ascontiguousarray(np_plan.forward(eye), dtype=np.float32)
        q_inv_np = np.ascontiguousarray(q_fwd_np.T, dtype=np.float32)
        ortho_fwd = torch.from_numpy(q_fwd_np).to(device=dev, dtype=torch.float32)
        ortho_inv = torch.from_numpy(q_inv_np).to(device=dev, dtype=torch.float32)
        ortho_fwd_fp16 = ortho_fwd.to(torch.float16).contiguous()
        ortho_inv_fp16 = ortho_inv.to(torch.float16).contiguous()

    return TorchFWHTPlan(
        dim=dim,
        rounds=rounds,
        seed=seed,
        device=dev,
        signs=signs,
        perms=perms,
        inv_perms=inv_perms,
        segments=segments,
        ortho_fwd=ortho_fwd,
        ortho_inv=ortho_inv,
        ortho_fwd_fp16=ortho_fwd_fp16,
        ortho_inv_fp16=ortho_inv_fp16,
    )


@lru_cache(maxsize=64)
def get_lloyd_max_torch(
    bits: int, beta: float, device_str: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (centroids, thresholds) float32 tensors on `device_str`."""
    dev = torch.device(device_str)
    c, th, _ = lloyd_max_gaussian(bits)
    c_s = np.ascontiguousarray(c * np.float32(beta), dtype=np.float32)
    th_s = np.ascontiguousarray(th * np.float32(beta), dtype=np.float32)
    return (
        torch.from_numpy(c_s).to(device=dev, dtype=torch.float32),
        torch.from_numpy(th_s).to(device=dev, dtype=torch.float32),
    )


@lru_cache(maxsize=64)
def get_lloyd_max_scalars(bits: int, beta: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return cached Python float (centroids, thresholds) to skip GPU scalar gathers."""
    c, th, _ = lloyd_max_gaussian(bits)
    c_t = tuple(float(v) for v in (c * np.float32(beta)))
    th_t = tuple(float(v) for v in (th * np.float32(beta)))
    return c_t, th_t


def _quantize_thresholds_torch(
    yn: torch.Tensor, thresholds: torch.Tensor, th_scalars: tuple[float, ...], bits: int
) -> torch.Tensor:
    """Exact device-native equivalent of np.searchsorted(thresholds, yn, side='left')."""
    if bits == 1:
        return (yn > th_scalars[0]).to(torch.uint8)
    if bits == 2:
        t0, t1, t2 = th_scalars
        return (
            (yn > t0).to(torch.uint8) + (yn > t1).to(torch.uint8) + (yn > t2).to(torch.uint8)
        )
    if bits == 4:
        # Pure compare-and-sum stays 100% on MPS/CUDA (avoids bucketize CPU fallback).
        return torch.sum(yn.unsqueeze(-1) > thresholds, dim=-1, dtype=torch.uint8)
    raise ValueError(f"Unsupported bit width {bits}; expected 1, 2, or 4")


def pack_nbits_torch(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack uint8 codes in [0, 2^bits - 1] along dim=-1 into compact uint8 bytes.

    Matches vector_quant._pack_nbits + np.packbits(..., bitorder='little') exactly:
    - bits=4: 2 codes/byte  (code0 in bits 0..3, code1 in bits 4..7)
    - bits=2: 4 codes/byte  (code0..3 in bits 0..1, 2..3, 4..5, 6..7)
    - bits=1: 8 codes/byte  (code0..7 in bits 0..7)
    """
    if bits not in (1, 2, 4):
        raise ValueError(f"Unsupported bit width {bits}; expected 1, 2, or 4")
    c = codes.to(torch.uint8)
    d = int(c.shape[-1])
    codes_per_byte = 8 // bits
    rem = d % codes_per_byte
    if rem != 0:
        pad = codes_per_byte - rem
        c = torch.nn.functional.pad(c, (0, pad), value=0)
    if bits == 4:
        return (c[..., 0::2] | (c[..., 1::2] << 4)).contiguous()
    if bits == 2:
        return (
            c[..., 0::4] | (c[..., 1::4] << 2) | (c[..., 2::4] << 4) | (c[..., 3::4] << 6)
        ).contiguous()
    return (
        c[..., 0::8]
        | (c[..., 1::8] << 1)
        | (c[..., 2::8] << 2)
        | (c[..., 3::8] << 3)
        | (c[..., 4::8] << 4)
        | (c[..., 5::8] << 5)
        | (c[..., 6::8] << 6)
        | (c[..., 7::8] << 7)
    ).contiguous()


def unpack_nbits_torch(packed: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Unpack compact uint8 payload back to integer codes of shape (..., dim)."""
    if bits not in (1, 2, 4):
        raise ValueError(f"Unsupported bit width {bits}; expected 1, 2, or 4")
    lead = packed.shape[:-1]
    n_bytes = int(packed.shape[-1])
    if bits == 4:
        codes = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).reshape(*lead, n_bytes * 2)
    elif bits == 2:
        codes = torch.stack(
            (packed & 0x03, (packed >> 2) & 0x03, (packed >> 4) & 0x03, (packed >> 6) & 0x03),
            dim=-1,
        ).reshape(*lead, n_bytes * 4)
    else:
        codes = torch.stack(
            (
                packed & 0x01,
                (packed >> 1) & 0x01,
                (packed >> 2) & 0x01,
                (packed >> 3) & 0x01,
                (packed >> 4) & 0x01,
                (packed >> 5) & 0x01,
                (packed >> 6) & 0x01,
                (packed >> 7) & 0x01,
            ),
            dim=-1,
        ).reshape(*lead, n_bytes * 8)
    return codes[..., :dim]


@dataclass
class PackedQuasiQuantTensor:
    """Live GPU/MPS/CPU bit-packed PinForge-QuasiQuant tensor container.

    Holds ONLY compact uint8 packed codes, FP16 per-token MMSE scales, and
    optional FP16 per-channel DC mean mu_K. No uncompressed KV copies exist.
    """

    packed: torch.Tensor  # uint8, shape (..., T, ceil(D * bits / 8))
    scale: torch.Tensor  # float16, shape (..., T, 1)
    channel_mean: torch.Tensor | None  # float16, shape (..., 1, D)
    dim: int
    bits: int
    rounds: int
    seed: int
    beta: float = 1.0
    transform: str = "fwht"

    @property
    def device(self) -> torch.device:
        return self.packed.device

    @property
    def seq_len(self) -> int:
        return int(self.packed.shape[-2])

    def nbytes_breakdown(self) -> dict[str, int]:
        """Exact allocated tensor bytes for every live buffer in this container."""
        pb = int(self.packed.numel() * self.packed.element_size())
        sb = int(self.scale.numel() * self.scale.element_size())
        mb = (
            int(self.channel_mean.numel() * self.channel_mean.element_size())
            if self.channel_mean is not None
            else 0
        )
        return {
            "packed_bytes": pb,
            "scale_bytes": sb,
            "channel_mean_bytes": mb,
            "total_bytes": pb + sb + mb,
        }

    def nbytes_total(self) -> int:
        """Exact total bytes across packed codes, FP16 scales, and optional FP16 mu_K."""
        return self.nbytes_breakdown()["total_bytes"]

    def append_inplace(self, other: PackedQuasiQuantTensor) -> None:
        """Append another packed chunk along sequence dim=-2, preserving anchor mu_K."""
        if (
            self.dim != other.dim
            or self.bits != other.bits
            or self.rounds != other.rounds
            or self.seed != other.seed
        ):
            raise ValueError("Cannot append PackedQuasiQuantTensor with mismatched codec config")
        self.packed = torch.cat((self.packed, other.packed), dim=-2)
        self.scale = torch.cat((self.scale, other.scale), dim=-2)

    def crop(self, max_length: int) -> None:
        """Truncate sequence dim=-2 to at most `max_length` tokens."""
        if self.seq_len <= max_length:
            return
        self.packed = self.packed[..., :max_length, :].contiguous()
        self.scale = self.scale[..., :max_length, :].contiguous()

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat along batch dim=0."""
        self.packed = self.packed.repeat_interleave(repeats, dim=0)
        self.scale = self.scale.repeat_interleave(repeats, dim=0)
        if self.channel_mean is not None:
            self.channel_mean = self.channel_mean.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select batch indices along dim=0."""
        idx = indices.to(self.packed.device)
        self.packed = self.packed.index_select(0, idx)
        self.scale = self.scale.index_select(0, idx)
        if self.channel_mean is not None:
            self.channel_mean = self.channel_mean.index_select(0, idx)

    def to(self, device: torch.device | str) -> PackedQuasiQuantTensor:
        """Move all packed buffers to another device."""
        dev = torch.device(device)
        return PackedQuasiQuantTensor(
            packed=self.packed.to(dev),
            scale=self.scale.to(dev),
            channel_mean=self.channel_mean.to(dev) if self.channel_mean is not None else None,
            dim=self.dim,
            bits=self.bits,
            rounds=self.rounds,
            seed=self.seed,
            beta=self.beta,
            transform=self.transform,
        )


def quasiquant_encode(
    x: torch.Tensor,
    *,
    bits: int = 2,
    rounds: int = 2,
    seed: int = 20261222,
    center_channels: bool = False,
    sink_safe_gate: bool = False,
    anchor_mean: torch.Tensor | None = None,
    beta: float = 1.0,
    transform: str = "auto",
) -> PackedQuasiQuantTensor:
    """Encode tensor `x` of shape (..., T, D) into a bit-packed uint8 QuasiQuant container.

    When `sink_safe_gate=True` (Theorem 2, PinForge v2.0), per-head channel centering is
    enabled strictly for heads satisfying ||k_0 - mu_K||_2^2 < ||k_0||_2^2 (0 hyperparameters),
    eliminating attention-sink norm inflation on bias-free architectures and 1-bit regimes.
    """
    if bits not in (1, 2, 4):
        raise ValueError(f"Unsupported bit width {bits}; expected 1, 2, or 4")
    d = int(x.shape[-1])
    dev_str = _device_key(x.device)
    plan = get_torch_fwht_plan(d, rounds, seed, dev_str)
    centroids, thresholds = get_lloyd_max_torch(bits, beta, dev_str)
    _, th_scalars = get_lloyd_max_scalars(bits, beta)

    mu_fp16: torch.Tensor | None
    x_f = x if x.dtype == torch.float32 else x.float()
    if anchor_mean is not None:
        mu_fp16 = anchor_mean.to(device=x.device, dtype=torch.float16)
        xn = x_f - mu_fp16.float()
    elif center_channels:
        mu_raw = x_f.mean(dim=-2, keepdim=True)
        if sink_safe_gate and x_f.shape[-2] >= 1:
            k0 = x_f[..., :1, :]
            n0_raw = torch.sum(k0 * k0, dim=-1, keepdim=True)
            n0_cen = torch.sum((k0 - mu_raw) * (k0 - mu_raw), dim=-1, keepdim=True)
            gate_mask = n0_cen < n0_raw
            if bool(torch.any(gate_mask).item()):
                mu_fp16 = torch.where(gate_mask, mu_raw, torch.zeros_like(mu_raw)).to(torch.float16)
                xn = x_f - mu_fp16.float()
            else:
                mu_fp16 = None
                xn = x_f
        else:
            mu_fp16 = mu_raw.to(torch.float16)
            xn = x_f - mu_fp16.float()
    else:
        mu_fp16 = None
        xn = x_f

    y = plan.forward(xn, transform=transform)
    sqrt_d = math.sqrt(float(d))
    inv_sqrt_d = 1.0 / sqrt_d
    norms = torch.linalg.vector_norm(y, ord=2, dim=-1, keepdim=True)
    yn = (y / torch.clamp(norms, min=1e-8)) * sqrt_d
    codes = _quantize_thresholds_torch(yn, thresholds, th_scalars, bits)
    y_hat = centroids[codes.long()] * inv_sqrt_d
    dot = torch.sum(y * y_hat, dim=-1, keepdim=True)
    hn2 = torch.sum(y_hat * y_hat, dim=-1, keepdim=True)
    sc = torch.clamp(dot / torch.clamp(hn2, min=1e-10), 0.0, 64.0).to(torch.float16)
    packed = pack_nbits_torch(codes, bits)

    return PackedQuasiQuantTensor(
        packed=packed,
        scale=sc,
        channel_mean=mu_fp16,
        dim=d,
        bits=bits,
        rounds=rounds,
        seed=seed,
        beta=beta,
        transform=transform,
    )


def quasiquant_decode(
    pq: PackedQuasiQuantTensor,
    *,
    out_dtype: torch.dtype = torch.float16,
    transform: str | None = None,
) -> torch.Tensor:
    """Decode a PackedQuasiQuantTensor back to (..., T, D) on its native device."""
    dev_str = _device_key(pq.device)
    tf_mode = pq.transform if transform is None else transform
    plan = get_torch_fwht_plan(pq.dim, pq.rounds, pq.seed, dev_str)
    centroids, _ = get_lloyd_max_torch(pq.bits, pq.beta, dev_str)
    inv_sqrt_d = 1.0 / math.sqrt(float(pq.dim))

    codes = unpack_nbits_torch(pq.packed, pq.bits, pq.dim).long()
    z_dec = (centroids[codes] * inv_sqrt_d) * pq.scale.float()
    xr = plan.inverse(z_dec, transform=tf_mode)
    if pq.channel_mean is not None:
        xr = xr + pq.channel_mean.float()
    return xr.to(out_dtype)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def quasiquant_roundtrip_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bits: int = 2,
    layer_idx: int = 0,
    seed: int = 20261222,
    rounds: int = 2,
    beta: float = 1.0,
    transform: str = "fwht",
    timed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, float, float]:
    """Compress and reconstruct one layer's K and V tensors on-device."""
    import time

    seed_k = seed + layer_idx * 31
    seed_v = seed + layer_idx * 31 + 1009

    if timed:
        _sync(k.device)
        t0 = time.perf_counter()
    pk = quasiquant_encode(
        k, bits=bits, rounds=rounds, seed=seed_k, center_channels=True, beta=beta, transform=transform
    )
    pv = quasiquant_encode(
        v, bits=bits, rounds=rounds, seed=seed_v, center_channels=False, beta=beta, transform=transform
    )
    if timed:
        _sync(k.device)
        t1 = time.perf_counter()
    k_hat = quasiquant_decode(pk, out_dtype=k.dtype, transform=transform)
    v_hat = quasiquant_decode(pv, out_dtype=v.dtype, transform=transform)
    if timed:
        _sync(k.device)
        t2 = time.perf_counter()
        q_ms = (t1 - t0) * 1000.0
        d_ms = (t2 - t1) * 1000.0
    else:
        q_ms = 0.0
        d_ms = 0.0
    total_bytes = pk.nbytes_total() + pv.nbytes_total()
    return k_hat, v_hat, total_bytes, q_ms, d_ms
