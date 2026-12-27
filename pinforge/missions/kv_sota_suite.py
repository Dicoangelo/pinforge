"""PinForge v1.2 KV-Cache 2026 SOTA Benchmark Suite.

Compares seven KV-cache compression methods head-to-head on identical frozen FP16
prefill caches across all layers of Qwen/Qwen2.5-1.5B (local_files_only=True,
MPS/CUDA/CPU) with strict byte-for-byte metadata accounting (every FP16 scale,
mean, std, lo/hi, norm, and codebook entry packed/counted in total_bytes):

1. fp16_oracle: Uncompressed FP16 baseline (16.000 bpd)
2. kivi_2024: ICML 2024 KIVI - per-channel K min-max uniform (4 B/head/ch) +
   per-token V min-max uniform (4 B/head/tok)
3. kvquant_nuq_2024: NeurIPS 2024 KVQuant-style empirical Non-Uniform Quantization
   (NUQ) - per-channel normalized K (4 B/head/ch mu,std) + per-token normalized V
   (4 B/head/tok mu,std) with layer-local 1D Lloyd-Max empirical codebooks
   (2 * 2^b B/layer counted explicitly)
4. qjl_2025: AAAI 2025 QJL - per-channel K quantization + 1-bit Johnson-Lindenstrauss
   unbiased residual sign sketch sign(S @ r) with exact asymmetric inner-product
   estimator (sqrt(pi/2)/m) * ||r||_2 * <S q, sign(S r)> injected directly into
   attention logits via a custom attention hook (matched 4/2/1 nominal bpd;
   at 1-bit, K uses FP16 per-channel mean mu_K + 1-bit QJL sketch)
5. polar_hadamard_2025: PolarQuant/TurboQuant-style pure 2-round randomized FWHT +
   Panter-Dite Gaussian Lloyd-Max + per-token FP16 MMSE scale (NO K DC centering)
6. pinforge_quasiquant_v12: PinForge prompt-local per-channel K DC centering mu_K
   (2 B/head/ch) + 2-round staggered FWHT + Panter-Dite Gaussian Lloyd-Max +
   per-token FP16 MMSE scale (2 B/head/tok) on K and V; zero external training
7. pinforge_v12_qjl_hybrid: PinForge mu_K centering + 2-round FWHT + Lloyd-Max at
   (b - 1) bits + 1-bit QJL unbiased residual sign sketch injected into attention
   logits (testing honestly whether hybrid QJL beats pure QuasiQuant or not)

Suites:
- Suite A: Official public Salesforce/wikitext wikitext-2-raw-v1 test split
  (16 non-overlapping 1,024-tok blocks, evaluated as 512 prefill + 128 cont =
  2,048 real WikiText-2 continuation tokens, SHA-256 pinned)
- Suite B: 4-task RULER long-context suite (1,024-2,048 tok contexts, 12 prompts
  per task = 48 live prompts: S-NIAH, MK-NIAH, Variable Tracking, Frequent-Word
  Extraction) built over disjoint WikiText-2 test prose
- Suite C: Real wall-clock quantize/dequantize latency (ms / 1,024 tokens across
  all layers) and exact KV-cache RAM (MB vs FP16)
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from pinforge.missions.vector_quant import (
    FWHTPlan,
    _bits_from_packed_payload,
    _bytes_from_bit_parts,
    _pack_nbits,
    _quantize_thresholds,
    _unpack_nbits,
    lloyd_max_gaussian,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B"
WIKITEXT2_PARQUET_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    "refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/test/0000.parquet"
)
DEFAULT_WIKITEXT2_PARQUET = Path("/tmp/wikitext2_test.parquet")
DEFAULT_WIKITEXT2_TXT = Path("/tmp/wikitext2_test.txt")
_FWHT_ROUNDS = 2
_NEEDLE_DEPTHS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
_SQRT_PI_OVER_2 = float(math.sqrt(math.pi / 2.0))
_DIGIT7_RE = re.compile(r"\b\d{7}\b")
_DIGIT5_RE = re.compile(r"\b\d{5}\b")
_QJL_ATTN_NAME = "pinforge_qjl_asym"

SOTA_METHODS_ORDERED: tuple[str, ...] = (
    "kivi_2024",
    "kvquant_nuq_2024",
    "kvquant_1pct_sparse",
    "qjl_2025",
    "polar_hadamard_2025",
    "pinforge_quasiquant_v12",
    "pinforge_v12_qjl_hybrid",
)
ALL_METHODS_WITH_ORACLE: tuple[str, ...] = ("fp16_oracle",) + SOTA_METHODS_ORDERED
QJL_METHODS: frozenset[str] = frozenset({"qjl_2025", "pinforge_v12_qjl_hybrid"})


# ---------------------------------------------------------------------------
# Cached deterministic transforms & fast bit-packing helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _get_fwht_plan(dim: int, rounds: int, seed: int) -> FWHTPlan:
    return FWHTPlan.build(dim, rounds, seed)


@lru_cache(maxsize=256)
def _get_qjl_matrix(dim: int, sketch_dim: int, seed: int) -> np.ndarray:
    """Deterministic i.i.d. N(0, 1) Johnson-Lindenstrauss matrix S of shape (m, d)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((sketch_dim, dim)).astype(np.float32)


def _mean_vec_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    return float(np.mean(cos))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class QJLLayerSketch:
    """Strictly 1-bit packed QJL residual sketch unpacked for attention logit injection."""

    s_mat: np.ndarray  # (m, D) float32 N(0, 1), deterministic from seed (0 cache bytes)
    packed_bits: np.ndarray  # (H, T, ceil(m/8)) uint8 packed sign bits
    z_signs_fp16: np.ndarray  # (H, T, m) float16 in {-1, +1}, unpacked strictly from packed_bits
    r_norm_fp16: np.ndarray  # (H, T) float16 residual L2 norms ||r||_2
    sketch_dim: int


@dataclass
class CompressedLayerResult:
    """Result of compressing one layer's (H, T, D) K and V tensors."""

    k_hat_fp16: np.ndarray
    v_hat_fp16: np.ndarray
    total_bytes: int
    k_bytes: int
    v_bytes: int
    k_cosine_base: float
    k_cosine_eff: float
    v_cosine: float
    quant_ms: float
    dequant_ms: float
    qjl_sketch: QJLLayerSketch | None = None


@dataclass
class CachedPrefillSample:
    """Frozen FP16 prefill KV tensors shared identically across all evaluated codecs."""

    sample_id: str
    task: str
    prefill_len: int
    cont_ids: Any  # torch.Tensor (1, cont_len) on device or None
    first_logits: Any  # torch.Tensor (1, 1, vocab) on device
    k_layers: list[np.ndarray]
    v_layers: list[np.ndarray]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Byte-packed codecs (every header, scale, mean, std, norm, codebook counted)
# ---------------------------------------------------------------------------


def _pack_uniform_minmax(
    arr: np.ndarray, bits: int, axis: int
) -> tuple[np.ndarray, int, float, float]:
    """Pack float32 (H, T, D) via min-max uniform quantization along `axis`.

    Header: FP16 (lo, hi) = 4 B per slice along non-reduced axes.
    """
    tq0 = time.perf_counter()
    h, t, d = arr.shape
    lo = arr.min(axis=axis, keepdims=True).astype(np.float16)
    hi = arr.max(axis=axis, keepdims=True).astype(np.float16)
    lo_f = lo.astype(np.float32)
    hi_f = hi.astype(np.float32)
    sc = np.maximum(hi_f - lo_f, 1e-8)
    levels = (1 << bits) - 1
    q = np.clip(np.round((arr - lo_f) / sc * levels), 0, levels).astype(np.uint8)

    flat_q = q.reshape(h, -1)
    payload_bytes = (flat_q.shape[1] * bits + 7) // 8
    packed = _bytes_from_bit_parts([_pack_nbits(flat_q, bits)], h, payload_bytes)
    assert packed.dtype == np.uint8 and packed.shape == (h, payload_bytes)
    header_bytes = int(lo.nbytes + hi.nbytes)
    total_bytes = int(packed.nbytes + header_bytes)
    quant_ms = (time.perf_counter() - tq0) * 1000.0

    td0 = time.perf_counter()
    bits_mat = _bits_from_packed_payload(packed)
    q_dec = _unpack_nbits(bits_mat, 0, flat_q.shape[1], bits).reshape(h, t, d).astype(np.float32)
    lo_d = lo.astype(np.float32)
    sc_d = np.maximum(hi.astype(np.float32) - lo_d, 1e-8)
    x_hat = lo_d + (q_dec / float(levels)) * sc_d
    dequant_ms = (time.perf_counter() - td0) * 1000.0
    return x_hat, total_bytes, quant_ms, dequant_ms


def _fit_empirical_lloyd_max_1d(norm_vals: np.ndarray, bits: int, n_iter: int = 16) -> np.ndarray:
    """Fit 2^bits empirical 1D Lloyd-Max centroids via quantile-init k-means, serialized as FP16."""
    levels = 1 << bits
    flat = norm_vals.ravel()
    max_sample = 8192
    if flat.size > max_sample:
        stride = max(1, flat.size // max_sample)
        sample = np.asarray(flat[::stride][:max_sample], dtype=np.float32)
    else:
        sample = np.asarray(flat, dtype=np.float32)
    sample = sample[np.isfinite(sample)]
    if sample.size < levels:
        c_g, _, _ = lloyd_max_gaussian(bits)
        return c_g.astype(np.float16)

    probs = (np.arange(levels, dtype=np.float64) + 0.5) / float(levels)
    centers = np.quantile(sample, probs).astype(np.float32)
    for _ in range(n_iter):
        thresholds = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(thresholds, sample, side="left")
        counts = np.bincount(idx, minlength=levels).astype(np.float32)
        sums = np.bincount(idx, weights=sample, minlength=levels).astype(np.float32)
        new_centers = np.where(counts > 0.0, sums / np.maximum(counts, 1.0), centers)
        if float(np.max(np.abs(new_centers - centers))) < 1e-4:
            centers = new_centers
            break
        centers = new_centers
    return np.sort(centers).astype(np.float16)


def _pack_kvquant_nuq(
    arr: np.ndarray, bits: int, axis: int
) -> tuple[np.ndarray, int, float, float]:
    """KVQuant-style empirical non-uniform Lloyd-Max quantizer (NUQ) along `axis`.

    Header bytes counted explicitly:
    - FP16 (mu, std) = 4 B per slice along non-reduced axes (per-channel for K, per-token for V)
    - Layer-shared empirical FP16 centroid codebook: 2 * 2^b bytes
    """
    tq0 = time.perf_counter()
    h, t, d = arr.shape
    mu = arr.mean(axis=axis, keepdims=True).astype(np.float16)
    std = arr.std(axis=axis, keepdims=True).astype(np.float16)
    mu_f = mu.astype(np.float32)
    std_f = np.maximum(std.astype(np.float32), 1e-6)
    norm_arr = (arr - mu_f) / std_f

    codebook_fp16 = _fit_empirical_lloyd_max_1d(norm_arr, bits=bits)
    cb_f = codebook_fp16.astype(np.float32)
    thresholds = 0.5 * (cb_f[:-1] + cb_f[1:])
    codes = _quantize_thresholds(norm_arr.reshape(-1, d), thresholds, bits).astype(np.uint8)
    codes = codes.reshape(h, t * d)
    payload_bytes = (t * d * bits + 7) // 8
    packed = _bytes_from_bit_parts([_pack_nbits(codes, bits)], h, payload_bytes)
    assert packed.dtype == np.uint8 and packed.shape == (h, payload_bytes)
    header_bytes = int(mu.nbytes + std.nbytes + codebook_fp16.nbytes)
    total_bytes = int(packed.nbytes + header_bytes)
    quant_ms = (time.perf_counter() - tq0) * 1000.0

    td0 = time.perf_counter()
    bits_mat = _bits_from_packed_payload(packed)
    codes_d = _unpack_nbits(bits_mat, 0, t * d, bits).reshape(h, t, d)
    cb_d = codebook_fp16.astype(np.float32)
    mu_d = mu.astype(np.float32)
    std_d = np.maximum(std.astype(np.float32), 1e-6)
    x_hat = mu_d + cb_d[codes_d] * std_d
    dequant_ms = (time.perf_counter() - td0) * 1000.0
    return x_hat, total_bytes, quant_ms, dequant_ms


def _pack_kvquant_1pct_sparse(
    arr: np.ndarray,
    bits: int,
    axis: int,
    *,
    sparse_frac: float = 0.01,
) -> tuple[np.ndarray, int, float, float]:
    """NeurIPS 2024 KVQuant Dense-and-Sparse NUQ with exact 1% FP16 outlier reserve.

    Along `axis` (axis=1 per-channel for K, axis=-1 per-token for V):
    1. Normalizes robustly via per-slice (median, MAD) and isolates the exact top
       `sparse_frac` (1.00% of elements) outliers by |x - med| / MAD across the layer,
       storing them uncompressed in FP16 CSR format.
    2. Fits slice (mu, std) and the layer-shared 1D empirical Lloyd-Max codebook strictly
       on the remaining ~99% inlier values so outliers never distort quantization bins.
    3. Counts EVERY byte honestly:
       - dense uint8 packed codes: ceil(H * T * D * bits / 8)
       - dense FP16 (mu, std): 4 * H * M bytes
       - layer-shared FP16 centroid codebook: 2 * 2^b bytes
       - sparse FP16 outlier values: 2 * nnz bytes
       - sparse column indices: 2 * nnz bytes (uint16 for len < 65,536, else uint32)
       - sparse CSR row pointers: (H * M + 1) * (2 B if nnz < 65,535 else 4 B)
    """
    tq0 = time.perf_counter()
    h, t, d = arr.shape
    x = np.ascontiguousarray(np.swapaxes(arr, axis, -1), dtype=np.float32)  # (H, M, L)
    _, m_rows, l_len = x.shape

    med = np.median(x, axis=-1, keepdims=True)
    dev_abs = np.abs(x - med)
    mad = np.maximum(np.median(dev_abs, axis=-1, keepdims=True) * np.float32(1.4826), np.float32(1e-6))
    score_flat = (dev_abs / mad).ravel()
    nnz_target = max(1, int(round(sparse_frac * x.size)))
    idx_top = np.argpartition(score_flat, score_flat.size - nnz_target)[score_flat.size - nnz_target :]
    outlier_mask = np.zeros(score_flat.size, dtype=bool)
    outlier_mask[idx_top] = True
    outlier_mask = outlier_mask.reshape(x.shape)
    inlier_mask = ~outlier_mask

    inlier_counts = np.maximum(inlier_mask.sum(axis=-1, keepdims=True).astype(np.float32), 1.0)
    mu_in = np.where(inlier_mask, x, 0.0).sum(axis=-1, keepdims=True) / inlier_counts
    var_in = np.where(inlier_mask, (x - mu_in) ** 2, 0.0).sum(axis=-1, keepdims=True) / inlier_counts
    mu_fp16 = mu_in.astype(np.float16)
    std_fp16 = np.sqrt(np.maximum(var_in, 1e-12)).astype(np.float16)
    mu_f = mu_fp16.astype(np.float32)
    std_f = np.maximum(std_fp16.astype(np.float32), 1e-6)

    norm_inliers_full = np.where(inlier_mask, (x - mu_f) / std_f, 0.0)
    inlier_vals = norm_inliers_full[inlier_mask]
    codebook_fp16 = _fit_empirical_lloyd_max_1d(inlier_vals, bits=bits)
    cb_f = codebook_fp16.astype(np.float32)
    thresholds = 0.5 * (cb_f[:-1] + cb_f[1:])

    codes = _quantize_thresholds(norm_inliers_full.reshape(-1, l_len), thresholds, bits).astype(np.uint8)
    codes = codes.reshape(h, m_rows * l_len)
    payload_bytes = (m_rows * l_len * bits + 7) // 8
    packed = _bytes_from_bit_parts([_pack_nbits(codes, bits)], h, payload_bytes)
    assert packed.dtype == np.uint8 and packed.shape == (h, payload_bytes)

    # Pack exact CSR sparse outlier reserve: FP16 value + uint16/uint32 col index + row_ptr.
    out_2d = outlier_mask.reshape(h * m_rows, l_len)
    row_idx, col_idx = np.nonzero(out_2d)
    nnz = int(row_idx.size)
    sparse_vals = x.reshape(h * m_rows, l_len)[row_idx, col_idx].astype(np.float16)
    col_dtype = np.uint16 if l_len < 65536 else np.uint32
    rptr_dtype = np.uint16 if nnz < 65535 else np.uint32
    sparse_cols = col_idx.astype(col_dtype)
    row_counts = np.bincount(row_idx, minlength=h * m_rows).astype(rptr_dtype)
    row_ptr = np.zeros(h * m_rows + 1, dtype=rptr_dtype)
    np.cumsum(row_counts, out=row_ptr[1:])

    dense_header_bytes = int(mu_fp16.nbytes + std_fp16.nbytes + codebook_fp16.nbytes)
    sparse_bytes = int(sparse_vals.nbytes + sparse_cols.nbytes + row_ptr.nbytes)
    total_bytes = int(packed.nbytes + dense_header_bytes + sparse_bytes)
    quant_ms = (time.perf_counter() - tq0) * 1000.0

    td0 = time.perf_counter()
    bits_mat = _bits_from_packed_payload(packed)
    codes_d = _unpack_nbits(bits_mat, 0, m_rows * l_len, bits).reshape(h, m_rows, l_len)
    cb_d = codebook_fp16.astype(np.float32)
    mu_d = mu_fp16.astype(np.float32)
    std_d = np.maximum(std_fp16.astype(np.float32), 1e-6)
    x_hat = mu_d + cb_d[codes_d] * std_d

    # Scatter exact FP16 sparse outliers back from CSR arrays.
    if nnz > 0:
        x_hat_2d = x_hat.reshape(h * m_rows, l_len)
        r_counts_d = np.diff(row_ptr.astype(np.int32))
        r_ids_d = np.repeat(np.arange(h * m_rows, dtype=np.int32), r_counts_d)
        x_hat_2d[r_ids_d, sparse_cols.astype(np.int32)] = sparse_vals.astype(np.float32)

    x_out = np.ascontiguousarray(np.swapaxes(x_hat, axis, -1), dtype=np.float32)
    assert x_out.shape == (h, t, d)
    dequant_ms = (time.perf_counter() - td0) * 1000.0
    return x_out, total_bytes, quant_ms, dequant_ms


def _pack_fwht_lloyd_max_fast(
    arr: np.ndarray,
    bits: int,
    plan: FWHTPlan,
    *,
    center_channels: bool = False,
    beta: float = 1.0,
) -> tuple[np.ndarray, int, float, float]:
    """Vectorized FWHT + Panter-Dite Gaussian Lloyd-Max + FP16 MMSE scale.

    Mathematically identical to pinforge.missions.qwen_kvcache._pack_fwht_lloyd_max,
    batched across all H heads cleanly for speed. Counts every header byte:
    - per-(head, token) FP16 MMSE scale: 2 * H * T bytes
    - optional per-(head, channel) FP16 mean mu_K: 2 * H * D bytes
    """
    tq0 = time.perf_counter()
    h, t, d = arr.shape
    c, th, _ = lloyd_max_gaussian(bits)
    c_s = (c * np.float32(beta)).astype(np.float32)
    th_s = (th * np.float32(beta)).astype(np.float32)

    if center_channels:
        mu = arr.mean(axis=1, keepdims=True).astype(np.float16)  # (H, 1, D)
        mu_f = mu.astype(np.float32)
        xn = arr - mu_f
        ch_hdr_bytes = int(mu.nbytes)
    else:
        mu = None
        mu_f = None
        xn = arr
        ch_hdr_bytes = 0

    rows = xn.reshape(h * t, d)
    y = plan.forward(rows)
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    yn = (y / np.maximum(norms, 1e-8)) * np.float32(math.sqrt(d))
    codes = _quantize_thresholds(yn, th_s, bits).astype(np.uint8)
    inv_sqrt_d = np.float32(1.0 / math.sqrt(d))
    y_hat = c_s[codes] * inv_sqrt_d
    dot = np.sum(y * y_hat, axis=1)
    hn2 = np.sum(y_hat * y_hat, axis=1)
    sc = np.clip(dot / np.maximum(hn2, 1e-10), 0.0, 64.0).astype(np.float16)

    payload_bytes_per_row = (d * bits + 7) // 8
    packed = _bytes_from_bit_parts([_pack_nbits(codes, bits)], h * t, payload_bytes_per_row)
    assert packed.dtype == np.uint8 and packed.shape == (h * t, payload_bytes_per_row)
    scale_hdr = sc.view(np.uint8).reshape(h * t, 2)
    total_bytes = int(packed.nbytes + scale_hdr.nbytes + ch_hdr_bytes)
    quant_ms = (time.perf_counter() - tq0) * 1000.0

    td0 = time.perf_counter()
    bits_mat = _bits_from_packed_payload(packed)
    codes_d = _unpack_nbits(bits_mat, 0, d, bits)
    sc_d = scale_hdr.copy().view(np.float16).reshape(h * t, 1).astype(np.float32)
    z_dec = (c_s[codes_d] * inv_sqrt_d) * sc_d
    xr = plan.inverse(z_dec).reshape(h, t, d)
    x_hat = (xr + mu_f) if mu_f is not None else xr
    dequant_ms = (time.perf_counter() - td0) * 1000.0
    return x_hat, total_bytes, quant_ms, dequant_ms


def _pack_channel_mean_only(arr: np.ndarray) -> tuple[np.ndarray, int, float, float]:
    """Store strictly FP16 per-(head, channel) mean mu_K (2 * H * D bytes) as 0-bit K base."""
    t0 = time.perf_counter()
    mu = arr.mean(axis=1, keepdims=True).astype(np.float16)
    total_bytes = int(mu.nbytes)
    q_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    x_hat = np.broadcast_to(mu.astype(np.float32), arr.shape).copy()
    d_ms = (time.perf_counter() - t1) * 1000.0
    return x_hat, total_bytes, q_ms, d_ms


def _pack_qjl_1bit(
    residual: np.ndarray,
    s_mat: np.ndarray,
) -> tuple[QJLLayerSketch, int, float, float]:
    """Pack 1-bit QJL sign sketch sign(S @ r) into uint8 + FP16 ||r||_2 norms.

    Unpacks strictly from uint8 byte payload to {-1, +1} float16 values.
    Returns (QJLLayerSketch, exact_total_bytes, quant_ms, dequant_ms).
    """
    tq0 = time.perf_counter()
    m = int(s_mat.shape[0])
    r_norm = np.linalg.norm(residual, axis=-1).astype(np.float16)  # 2 B/head/tok
    proj = residual @ s_mat.T  # (H, T, m)
    sign_bits = (proj >= 0.0).astype(np.uint8)
    packed = np.packbits(sign_bits, axis=-1, bitorder="little")  # (H, T, ceil(m/8))
    total_bytes = int(packed.nbytes + r_norm.nbytes)
    quant_ms = (time.perf_counter() - tq0) * 1000.0

    td0 = time.perf_counter()
    unpacked_bits = np.unpackbits(packed, axis=-1, bitorder="little")[:, :, :m]
    z_signs_fp16 = (unpacked_bits.astype(np.float16) * np.float16(2.0)) - np.float16(1.0)
    dequant_ms = (time.perf_counter() - td0) * 1000.0

    sketch = QJLLayerSketch(
        s_mat=s_mat,
        packed_bits=packed,
        z_signs_fp16=z_signs_fp16,
        r_norm_fp16=r_norm,
        sketch_dim=m,
    )
    return sketch, total_bytes, quant_ms, dequant_ms


def _qjl_effective_k_for_cosine(k_base: np.ndarray, sketch: QJLLayerSketch) -> np.ndarray:
    """Materialize k_eff = k_base + (sqrt(pi/2)/m) * ||r||_2 * (z @ S) strictly for cosine audit."""
    coeff = np.float32(_SQRT_PI_OVER_2 / float(sketch.sketch_dim))
    corr = (sketch.z_signs_fp16.astype(np.float32) @ sketch.s_mat) * (
        sketch.r_norm_fp16.astype(np.float32)[..., None] * coeff
    )
    return k_base + corr


def compress_kv_layer_sota(
    k_fp16: np.ndarray,
    v_fp16: np.ndarray,
    *,
    method: str,
    bits: int,
    layer_idx: int,
    seed: int = 20261222,
    compute_eff_cos: bool = True,
) -> CompressedLayerResult:
    """Compress one layer's (H, T, D) K and V tensors under any of the 7 SOTA methods."""
    if method == "fp16_oracle":
        kb = int(k_fp16.nbytes)
        vb = int(v_fp16.nbytes)
        return CompressedLayerResult(
            k_hat_fp16=k_fp16.copy(),
            v_hat_fp16=v_fp16.copy(),
            total_bytes=kb + vb,
            k_bytes=kb,
            v_bytes=vb,
            k_cosine_base=1.0,
            k_cosine_eff=1.0,
            v_cosine=1.0,
            quant_ms=0.0,
            dequant_ms=0.0,
            qjl_sketch=None,
        )

    if bits not in (1, 2, 4):
        raise ValueError(f"Unsupported KV-cache bit width {bits}; expected 1, 2, or 4")

    k_f = k_fp16.astype(np.float32, copy=False)
    v_f = v_fp16.astype(np.float32, copy=False)
    d = int(k_f.shape[-1])
    sketch: QJLLayerSketch | None = None

    if method == "kivi_2024":
        kh, bk, qk, dk = _pack_uniform_minmax(k_f, bits=bits, axis=1)
        vh, bv, qv, dv = _pack_uniform_minmax(v_f, bits=bits, axis=-1)
    elif method == "kvquant_nuq_2024":
        kh, bk, qk, dk = _pack_kvquant_nuq(k_f, bits=bits, axis=1)
        vh, bv, qv, dv = _pack_kvquant_nuq(v_f, bits=bits, axis=-1)
    elif method == "kvquant_1pct_sparse":
        kh, bk, qk, dk = _pack_kvquant_1pct_sparse(k_f, bits=bits, axis=1, sparse_frac=0.01)
        vh, bv, qv, dv = _pack_kvquant_1pct_sparse(v_f, bits=bits, axis=-1, sparse_frac=0.01)
    elif method == "qjl_2025":
        s_mat = _get_qjl_matrix(d, d, seed + layer_idx * 97 + 5003)
        if bits == 1:
            k_base, bk_base, qkb, dkb = _pack_channel_mean_only(k_f)
        else:
            k_base, bk_base, qkb, dkb = _pack_uniform_minmax(k_f, bits=bits - 1, axis=1)
        sketch, bk_qjl, qkq, dkq = _pack_qjl_1bit(k_f - k_base, s_mat)
        kh = k_base
        bk = bk_base + bk_qjl
        qk = qkb + qkq
        dk = dkb + dkq
        vh, bv, qv, dv = _pack_uniform_minmax(v_f, bits=bits, axis=-1)
    elif method == "polar_hadamard_2025":
        plan_k = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31)
        plan_v = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31 + 1009)
        kh, bk, qk, dk = _pack_fwht_lloyd_max_fast(k_f, bits=bits, plan=plan_k, center_channels=False)
        vh, bv, qv, dv = _pack_fwht_lloyd_max_fast(v_f, bits=bits, plan=plan_v, center_channels=False)
    elif method == "pinforge_quasiquant_v12":
        plan_k = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31)
        plan_v = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31 + 1009)
        kh, bk, qk, dk = _pack_fwht_lloyd_max_fast(k_f, bits=bits, plan=plan_k, center_channels=True)
        vh, bv, qv, dv = _pack_fwht_lloyd_max_fast(v_f, bits=bits, plan=plan_v, center_channels=False)
    elif method == "pinforge_quasiquant_v2":
        # Theorem 2 (Parameter-Free Sink-Safe DC Gate): center head h iff ||k_{h,0} - mu_h||^2 < ||k_{h,0}||^2
        # Equivalently 2 <k_{h,0}, mu_h> > ||mu_h||^2. Stores mu_h ONLY for centered heads (+1 B gate mask).
        plan_k = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31)
        plan_v = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31 + 1009)
        h_cnt = int(k_f.shape[0])
        kh = np.empty_like(k_f)
        bk = (h_cnt + 7) // 8  # exact bitmask bytes recording which heads carry mu_K
        qk = 0.0
        dk = 0.0
        for hi in range(h_cnt):
            k_head = k_f[hi : hi + 1]
            mu_h = k_head.mean(axis=1, keepdims=True)
            n0_raw = float(np.sum(k_head[:, 0, :] ** 2))
            n0_cen = float(np.sum((k_head[:, 0, :] - mu_h[:, 0, :]) ** 2))
            do_center = bool(n0_cen < n0_raw)
            kh_i, bk_i, qk_i, dk_i = _pack_fwht_lloyd_max_fast(
                k_head, bits=bits, plan=plan_k, center_channels=do_center
            )
            kh[hi : hi + 1] = kh_i
            bk += bk_i
            qk += qk_i
            dk += dk_i
        vh, bv, qv, dv = _pack_fwht_lloyd_max_fast(v_f, bits=bits, plan=plan_v, center_channels=False)
    elif method == "pinforge_v12_qjl_hybrid":
        plan_k = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31)
        plan_v = _get_fwht_plan(d, _FWHT_ROUNDS, seed + layer_idx * 31 + 1009)
        s_mat = _get_qjl_matrix(d, d, seed + layer_idx * 97 + 5003)
        if bits == 1:
            k_base, bk_base, qkb, dkb = _pack_channel_mean_only(k_f)
        else:
            k_base, bk_base, qkb, dkb = _pack_fwht_lloyd_max_fast(
                k_f, bits=bits - 1, plan=plan_k, center_channels=True
            )
        sketch, bk_qjl, qkq, dkq = _pack_qjl_1bit(k_f - k_base, s_mat)
        kh = k_base
        bk = bk_base + bk_qjl
        qk = qkb + qkq
        dk = dkb + dkq
        vh, bv, qv, dv = _pack_fwht_lloyd_max_fast(v_f, bits=bits, plan=plan_v, center_channels=False)
    else:
        raise ValueError(f"Unknown KV-cache SOTA method: {method!r}")

    k_cos_base = _mean_vec_cosine(k_f, kh) if compute_eff_cos else 0.0
    if sketch is not None and compute_eff_cos:
        k_eff = _qjl_effective_k_for_cosine(kh, sketch)
        k_cos_eff = _mean_vec_cosine(k_f, k_eff)
    else:
        k_cos_eff = k_cos_base
    v_cos = _mean_vec_cosine(v_f, vh) if compute_eff_cos else 0.0

    return CompressedLayerResult(
        k_hat_fp16=kh.astype(np.float16),
        v_hat_fp16=vh.astype(np.float16),
        total_bytes=int(bk + bv),
        k_bytes=int(bk),
        v_bytes=int(bv),
        k_cosine_base=k_cos_base,
        k_cosine_eff=k_cos_eff,
        v_cosine=v_cos,
        quant_ms=qk + qv,
        dequant_ms=dk + dv,
        qjl_sketch=sketch,
    )


# ---------------------------------------------------------------------------
# Custom asymmetric inner-product QJL attention hook for Transformers
# ---------------------------------------------------------------------------

_ACTIVE_QJL_CONTEXT: dict[int, tuple[Any, Any, Any]] | None = None


def _qjl_asym_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Exact asymmetric QJL attention: <q, k_hat> + (sqrt(pi/2)/m)*||r||_2*<S q, sign(S r)>."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    q_f = query.float()
    k_f = key_states.float()
    attn_weights = torch.matmul(q_f, k_f.transpose(2, 3)) * scaling

    ctx = _ACTIVE_QJL_CONTEXT
    if ctx is not None:
        entry = ctx.get(module.layer_idx)
        if entry is not None:
            s_t, z_signs, r_norm_scaled = entry
            t_pre = z_signs.shape[2]
            sq = torch.matmul(q_f, s_t)  # (B, H_q, T_q, m)
            z_rep = repeat_kv(z_signs, module.num_key_value_groups).float()
            r_rep = repeat_kv(r_norm_scaled, module.num_key_value_groups).float()
            qjl_delta = torch.matmul(sq, z_rep.transpose(2, 3)) * r_rep
            attn_weights[:, :, :, :t_pre] = attn_weights[:, :, :, :t_pre] + qjl_delta

    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask.float()
    elif q_f.shape[2] > 1:
        # Transformers omits the 4D causal mask for custom attention backends;
        # enforce exact causal masking for continuation chunks (q_len > 1).
        q_len = int(q_f.shape[2])
        k_len = int(key_states.shape[-2])
        causal = torch.triu(
            torch.full((q_len, k_len), float("-inf"), device=attn_weights.device, dtype=attn_weights.dtype),
            diagonal=k_len - q_len + 1,
        )
        attn_weights = attn_weights + causal[None, None, :, :]

    attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if dropout > 0.0 and module.training:
        attn_probs = F.dropout(attn_probs, p=dropout, training=True)
    attn_output = torch.matmul(attn_probs, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_probs


@contextlib.contextmanager
def qjl_attention_scope(
    model: Any,
    sketches: list[QJLLayerSketch | None] | None,
    device: str,
) -> Iterator[None]:
    """Activate exact asymmetric QJL logit injection across all layers for a forward pass."""
    global _ACTIVE_QJL_CONTEXT
    if not sketches or all(s is None for s in sketches):
        yield
        return

    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if _QJL_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[_QJL_ATTN_NAME] = _qjl_asym_attention_forward

    scaling = 1.0 / math.sqrt(float(model.config.hidden_size // model.config.num_attention_heads))
    s_tensor_cache: dict[int, Any] = {}
    ctx: dict[int, tuple[Any, Any, Any]] = {}
    for l_idx, sk in enumerate(sketches):
        if sk is None:
            continue
        s_key = id(sk.s_mat)
        s_t = s_tensor_cache.get(s_key)
        if s_t is None:
            s_t = torch.from_numpy(np.ascontiguousarray(sk.s_mat.T, dtype=np.float32)).to(device)
            s_tensor_cache[s_key] = s_t
        z_t = torch.from_numpy(np.ascontiguousarray(sk.z_signs_fp16, dtype=np.float16))[None].to(device)
        coeff = _SQRT_PI_OVER_2 / float(sk.sketch_dim) * scaling
        r_scaled = (sk.r_norm_fp16.astype(np.float32) * coeff).astype(np.float32)
        r_t = torch.from_numpy(np.ascontiguousarray(r_scaled))[None, :, None, :].to(device)
        ctx[l_idx] = (s_t, z_t, r_t)

    prev_impl = model.config._attn_implementation
    prev_ctx = _ACTIVE_QJL_CONTEXT
    prev_layer_impls = [layer.self_attn.config._attn_implementation for layer in model.model.layers]
    _ACTIVE_QJL_CONTEXT = ctx
    model.config._attn_implementation = _QJL_ATTN_NAME
    for layer in model.model.layers:
        layer.self_attn.config._attn_implementation = _QJL_ATTN_NAME
    try:
        yield
    finally:
        _ACTIVE_QJL_CONTEXT = prev_ctx
        model.config._attn_implementation = prev_impl
        for layer, impl in zip(model.model.layers, prev_layer_impls, strict=True):
            layer.self_attn.config._attn_implementation = impl


# ---------------------------------------------------------------------------
# Official WikiText-2 test corpus loader (SHA-256 pinned, never committed)
# ---------------------------------------------------------------------------


def load_wikitext2_test_text(
    parquet_path: Path = DEFAULT_WIKITEXT2_PARQUET,
    txt_cache_path: Path = DEFAULT_WIKITEXT2_TXT,
) -> tuple[str, dict[str, Any]]:
    """Read official Salesforce/wikitext wikitext-2-raw-v1 test Parquet with SHA-256 pin."""
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"WikiText-2 test parquet not found at {parquet_path}. "
            f"Download from: {WIKITEXT2_PARQUET_URL}"
        )
    sha = _sha256_file(parquet_path)
    n_bytes = int(parquet_path.stat().st_size)
    text = ""
    reader = ""

    # Prefer direct in-process parquet readers if installed.
    try:
        import duckdb  # type: ignore[import-not-found]

        rows = duckdb.execute(f"SELECT text FROM read_parquet('{parquet_path}')").fetchall()
        text = "".join(r[0] for r in rows)
        reader = f"duckdb-{duckdb.__version__}"
    except Exception:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            table = pq.read_table(str(parquet_path), columns=["text"])
            text = "".join(table["text"].to_pylist())
            reader = "pyarrow"
        except Exception:
            duckdb_py = os.environ.get("PINFORGE_DUCKDB_PYTHON")
            if txt_cache_path.is_file() and txt_cache_path.stat().st_size > 1_000_000:
                text = txt_cache_path.read_text(encoding="utf-8")
                reader = "duckdb_exported_txt_cache"
            elif duckdb_py and Path(duckdb_py).is_file():
                cmd = [
                    duckdb_py,
                    "-c",
                    (
                        "import duckdb; "
                        "rows = duckdb.execute("
                        f"\"SELECT text FROM read_parquet('{parquet_path}')\").fetchall(); "
                        f"open('{txt_cache_path}','w',encoding='utf-8').write("
                        "''.join(r[0] for r in rows))"
                    ),
                ]
                subprocess.run(cmd, check=True)
                text = txt_cache_path.read_text(encoding="utf-8")
                reader = "duckdb_subprocess_export"
            else:
                raise RuntimeError("Install duckdb or pyarrow to parse wikitext2_test.parquet")

    meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "test",
        "source_url": WIKITEXT2_PARQUET_URL,
        "parquet_bytes": n_bytes,
        "parquet_sha256": sha,
        "text_chars": len(text),
        "text_words": len(text.split()),
        "reader": reader,
    }
    return text, meta


def build_wikitext2_windows(
    tok: Any,
    text: str,
    *,
    n_windows: int = 16,
    block_stride: int = 1024,
    prefill_len: int = 512,
    cont_len: int = 128,
) -> tuple[list[list[int]], list[list[int]], dict[str, Any]]:
    """Slice non-overlapping WikiText-2 test blocks into (prefill_ids, cont_ids)."""
    if prefill_len + cont_len > block_stride:
        raise ValueError("prefill_len + cont_len must be <= block_stride")
    all_ids = tok(text, add_special_tokens=False).input_ids
    needed = n_windows * block_stride
    if len(all_ids) < needed:
        raise ValueError(f"WikiText-2 test tokens ({len(all_ids)}) < required ({needed})")

    prefill_list: list[list[int]] = []
    cont_list: list[list[int]] = []
    pool_hash = hashlib.sha256()
    for i in range(n_windows):
        start = i * block_stride
        block = all_ids[start : start + block_stride]
        pool_hash.update(np.asarray(block, dtype=np.int32).tobytes())
        prefill_list.append(block[:prefill_len])
        cont_list.append(block[prefill_len : prefill_len + cont_len])

    meta = {
        "total_wikitext2_test_tokens": len(all_ids),
        "n_windows": n_windows,
        "block_stride_tokens": block_stride,
        "total_pool_tokens": needed,
        "prefill_tokens_per_window": prefill_len,
        "cont_tokens_per_window": cont_len,
        "total_cont_tokens": n_windows * cont_len,
        "non_overlapping": True,
        "token_pool_sha256": pool_hash.hexdigest(),
    }
    return prefill_list, cont_list, meta


# ---------------------------------------------------------------------------
# Suite B: Official 4-Task RULER Long-Context Builder (1,024-2,048 tokens)
# ---------------------------------------------------------------------------

_KEY_NAMES: tuple[str, ...] = (
    "emerald-lantern",
    "cobalt-harbor",
    "amber-ridge",
    "silver-compass",
    "scarlet-beacon",
    "ivory-meadow",
    "granite-spire",
    "crimson-falcon",
    "indigo-anchor",
    "copper-summit",
    "velvet-canyon",
    "quartz-cedar",
    "cedar-monolith",
    "topaz-delta",
    "obsidian-arch",
    "saffron-bridge",
)

_CODE_WORDS: tuple[str, ...] = (
    "kestrel",
    "barium",
    "zenith",
    "marimba",
    "thistle",
    "calypso",
    "quartzite",
    "meridian",
    "verbena",
    "halcyon",
    "tamarind",
    "basalt",
    "solstice",
    "cobalt",
    "albatross",
    "ochre",
)

_VAR_NAMES: tuple[str, ...] = (
    "AX1", "BX2", "CX3", "DX4",
    "EP1", "FP2", "GP3", "HP4",
    "JR1", "KR2", "LR3", "MR4",
    "NV1", "PV2", "QV3", "RV4",
    "ST1", "TT2", "UT3", "VT4",
)


def _extract_haystack_paragraphs(wikitext_text: str, start_char: int = 180_000) -> list[str]:
    """Extract clean WikiText-2 test prose paragraphs strictly disjoint from Suite A."""
    slice_text = wikitext_text[start_char:]
    paras: list[str] = []
    for raw in slice_text.split("\n"):
        line = raw.strip()
        if len(line) < 220 or line.startswith("="):
            continue
        paras.append(line)
    if len(paras) < 80:
        raise ValueError(f"Insufficient WikiText-2 haystack paragraphs: {len(paras)}")
    return paras


def _build_haystack_segments(
    tok: Any,
    paras: list[str],
    rng: np.random.Generator,
    *,
    target_tokens: int,
) -> list[str]:
    """Assemble disjoint WikiText-2 paragraphs until token count >= target_tokens."""
    chosen: list[str] = []
    total_tok = 0
    order = rng.permutation(len(paras))
    for idx in order:
        p = paras[int(idx)]
        pt = len(tok(p, add_special_tokens=False).input_ids)
        if pt < 35 or pt > 380:
            continue
        chosen.append(p)
        total_tok += pt
        if total_tok >= target_tokens:
            break
    return chosen


def _insert_at_depth(segments: list[str], insertions: list[tuple[float, str]]) -> str:
    """Insert (depth_fraction, text) markers cleanly on paragraph boundaries."""
    n = len(segments)
    buckets: dict[int, list[str]] = {}
    for depth, needle in insertions:
        pos = max(0, min(n, int(round(depth * n))))
        buckets.setdefault(pos, []).append(needle)
    parts: list[str] = []
    for i in range(n + 1):
        if i in buckets:
            parts.extend(buckets[i])
        if i < n:
            parts.append(segments[i])
    return "\n\n".join(parts)


def build_ruler_suite_prompts(
    tok: Any,
    wikitext_text: str,
    *,
    n_per_task: int = 12,
    seed: int = 20261222,
    haystack_tokens: int = 1150,
) -> dict[str, list[dict[str, Any]]]:
    """Construct 4-task RULER suite (48 prompts, 1,024-2,048 tokens each) over WikiText-2 prose."""
    rng = np.random.default_rng(seed)
    paras = _extract_haystack_paragraphs(wikitext_text, start_char=200_000)
    suite: dict[str, list[dict[str, Any]]] = {
        "ruler_s_niah": [],
        "ruler_mk_niah": [],
        "ruler_vt": [],
        "ruler_fwe": [],
    }

    # Task 1: S-NIAH (single 7-digit magic number across depths 10/30/50/70/90%)
    for i in range(n_per_task):
        depth = _NEEDLE_DEPTHS[i % len(_NEEDLE_DEPTHS)]
        segs = _build_haystack_segments(tok, paras, rng, target_tokens=haystack_tokens)
        key = _KEY_NAMES[int(rng.integers(0, len(_KEY_NAMES)))]
        number = f"{int(rng.integers(1000000, 9999999))}"
        needle = (
            f"IMPORTANT RECORD: The special magic number for {key} is {number}. "
            f"Keep in mind that the special magic number for {key} is {number}."
        )
        body = _insert_at_depth(segs, [(depth, needle)])
        prompt = (
            f"Find the special magic number hidden in the text below.\n\n{body}\n\n"
            f"What is the special magic number for {key}? "
            f"The special magic number for {key} is"
        )
        suite["ruler_s_niah"].append(
            {
                "sample_id": f"s_niah_{i:02d}",
                "task": "ruler_s_niah",
                "depth_fraction": float(depth),
                "target": number,
                "distractors": [],
                "prompt": prompt,
                "max_new_tokens": 12,
            }
        )

    # Task 2: MK-NIAH (4 distinct keys buried, query asks for 1 specific key)
    mk_depths = (0.15, 0.38, 0.62, 0.85)
    for i in range(n_per_task):
        segs = _build_haystack_segments(tok, paras, rng, target_tokens=haystack_tokens)
        key_idx = rng.choice(len(_KEY_NAMES), size=4, replace=False)
        keys = [_KEY_NAMES[int(k)] for k in key_idx]
        nums: list[str] = []
        while len(nums) < 4:
            cand = f"{int(rng.integers(1000000, 9999999))}"
            if cand not in nums:
                nums.append(cand)
        insertions = [
            (
                mk_depths[j],
                f"IMPORTANT RECORD: The special magic number for {keys[j]} is {nums[j]}.",
            )
            for j in range(4)
        ]
        target_slot = i % 4
        target_key = keys[target_slot]
        target_num = nums[target_slot]
        distractors = [nums[j] for j in range(4) if j != target_slot]
        body = _insert_at_depth(segs, insertions)
        prompt = (
            "Four distinct special magic numbers are recorded inside the text below.\n\n"
            f"{body}\n\n"
            f"From the four records above, what is the special magic number for {target_key}? "
            f"The special magic number for {target_key} is"
        )
        suite["ruler_mk_niah"].append(
            {
                "sample_id": f"mk_niah_{i:02d}",
                "task": "ruler_mk_niah",
                "depth_fraction": float(mk_depths[target_slot]),
                "target": target_num,
                "distractors": distractors,
                "prompt": prompt,
                "max_new_tokens": 12,
            }
        )

    # Task 3: VT (Variable Tracking: 3-hop chain V1=num, V2=V1, V3=V2 scattered in haystack)
    vt_depths = (0.14, 0.48, 0.80)
    for i in range(n_per_task):
        segs = _build_haystack_segments(tok, paras, rng, target_tokens=haystack_tokens)
        v_idx = rng.choice(len(_VAR_NAMES), size=3, replace=False)
        v1, v2, v3 = [_VAR_NAMES[int(x)] for x in v_idx]
        val = f"{int(rng.integers(10000, 99999))}"
        # Distractor variable
        d_pool = [vn for vn in _VAR_NAMES if vn not in (v1, v2, v3)]
        dv = d_pool[int(rng.integers(0, len(d_pool)))]
        dval = f"{int(rng.integers(10000, 99999))}"
        while dval == val:
            dval = f"{int(rng.integers(10000, 99999))}"
        insertions = [
            (vt_depths[0], f"VAR {v1} = {val}. (Note: VAR {dv} = {dval}.)"),
            (vt_depths[1], f"VAR {v2} = {v1}."),
            (vt_depths[2], f"VAR {v3} = {v2}."),
        ]
        body = _insert_at_depth(segs, insertions)
        prompt = (
            "Example: VAR P1 = 12345. VAR P2 = P1. VAR P3 = P2. "
            "Therefore, the final value of P3 is 12345.\n\n"
            "Track the variable assignments scattered in the text below.\n\n"
            f"{body}\n\n"
            f"Following the assignment chain above ({v1} -> {v2} -> {v3}), "
            f"the final value of {v3} is"
        )
        suite["ruler_vt"].append(
            {
                "sample_id": f"vt_{i:02d}",
                "task": "ruler_vt",
                "depth_fraction": float(vt_depths[0]),
                "target": val,
                "distractors": [dval],
                "prompt": prompt,
                "max_new_tokens": 10,
            }
        )

    # Task 4: FWE (Frequent-Word Extraction: identify most frequent rare codeword in haystack)
    for i in range(n_per_task):
        segs = _build_haystack_segments(tok, paras, rng, target_tokens=haystack_tokens)
        cw_idx = rng.choice(len(_CODE_WORDS), size=4, replace=False)
        words = [_CODE_WORDS[int(x)] for x in cw_idx]
        target_slot = i % 4
        target_word = words[target_slot]
        distractors = [words[j] for j in range(4) if j != target_slot]
        insertions: list[tuple[float, str]] = []
        # Target appears 10 times spread evenly; each distractor appears 1 time.
        for d_pos in np.linspace(0.06, 0.94, 10):
            insertions.append((float(d_pos), f"***KEYWORD: {target_word}***"))
        for dj, dw in enumerate(distractors):
            d_pos = float(np.clip(0.20 + dj * 0.28, 0.05, 0.95))
            insertions.append((d_pos, f"***KEYWORD: {dw}***"))
        insertions.sort(key=lambda x: x[0])
        body = _insert_at_depth(segs, insertions)
        opts = ", ".join(sorted(words))
        prompt = (
            f"Repeated marker tags of the form ***KEYWORD: word*** appear in the passage below.\n\n"
            f"{body}\n\n"
            f"Candidate keywords: {opts}.\n"
            "Question: Which candidate keyword appeared the most times in the passage above?\n"
            "Answer: The keyword that appeared most frequently is"
        )
        suite["ruler_fwe"].append(
            {
                "sample_id": f"fwe_{i:02d}",
                "task": "ruler_fwe",
                "depth_fraction": 0.50,
                "target": target_word,
                "distractors": distractors,
                "prompt": prompt,
                "max_new_tokens": 8,
            }
        )

    return suite


def _check_ruler_hit(task: str, decoded_text: str, target: str, distractors: list[str]) -> bool:
    low = decoded_text.lower()
    tgt = target.lower()
    if task in ("ruler_s_niah", "ruler_mk_niah"):
        found = _DIGIT7_RE.findall(decoded_text)
        return (tgt in found or tgt in decoded_text) and all(d not in decoded_text for d in distractors)
    if task == "ruler_vt":
        found = _DIGIT5_RE.findall(decoded_text)
        return (tgt in found or tgt in decoded_text) and all(d not in decoded_text for d in distractors)
    if task == "ruler_fwe":
        hit_tgt = re.search(rf"\b{re.escape(tgt)}\b", low) is not None
        hit_dist = any(re.search(rf"\b{re.escape(d.lower())}\b", low) is not None for d in distractors)
        return hit_tgt and not hit_dist
    return tgt in low


# ---------------------------------------------------------------------------
# Hugging Face model loading & cache evaluation
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def load_local_model(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    device: str | None = None,
    local_files_only: bool = True,
) -> tuple[Any, Any, str]:
    """Load HF causal LM in FP16 (offline by default on MPS/CPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    key = f"{model_id}:{device}:{local_files_only}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=local_files_only, dtype=torch.float16
    ).to(device)
    model.eval()
    _MODEL_CACHE[key] = (tok, model, device)
    return tok, model, device


def _extract_cache_layers(cache: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            k_list.append(layer.keys[0].detach().cpu().numpy().copy())
            v_list.append(layer.values[0].detach().cpu().numpy().copy())
    else:
        for k_t, v_t in zip(cache.key_cache, cache.value_cache, strict=True):
            k_list.append(k_t[0].detach().cpu().numpy().copy())
            v_list.append(v_t[0].detach().cpu().numpy().copy())
    return k_list, v_list


def _build_dynamic_cache(
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
    device: str,
) -> Any:
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for l_idx, (k_np, v_np) in enumerate(zip(k_layers, v_layers, strict=True)):
        kt = torch.from_numpy(np.ascontiguousarray(k_np, dtype=np.float16))[None].to(device)
        vt = torch.from_numpy(np.ascontiguousarray(v_np, dtype=np.float16))[None].to(device)
        cache.update(kt, vt, l_idx)
    return cache


def _sync_device(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def _prefill_token_ids(
    model: Any,
    device: str,
    prefill_ids: list[int],
    cont_ids_list: list[int] | None,
    *,
    sample_id: str,
    task: str,
    metadata: dict[str, Any] | None = None,
) -> CachedPrefillSample:
    import torch

    pre_t = torch.tensor([prefill_ids], dtype=torch.long, device=device)
    cont_t = (
        torch.tensor([cont_ids_list], dtype=torch.long, device=device)
        if cont_ids_list is not None
        else None
    )
    with torch.no_grad():
        p_out = model(pre_t, use_cache=True)
    _sync_device(device)
    k_layers, v_layers = _extract_cache_layers(p_out.past_key_values)
    first_logits = p_out.logits[:, -1:, :].detach().clone()
    return CachedPrefillSample(
        sample_id=sample_id,
        task=task,
        prefill_len=len(prefill_ids),
        cont_ids=cont_t,
        first_logits=first_logits,
        k_layers=k_layers,
        v_layers=v_layers,
        metadata=dict(metadata or {}),
    )


def _compress_sample(
    sample: CachedPrefillSample,
    *,
    method: str,
    bits: int,
    seed: int,
    compute_eff_cos: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[QJLLayerSketch | None], dict[str, float]]:
    kh_all: list[np.ndarray] = []
    vh_all: list[np.ndarray] = []
    sketches: list[QJLLayerSketch | None] = []
    total_bytes = 0
    k_bytes = 0
    v_bytes = 0
    k_cos_base_l: list[float] = []
    k_cos_eff_l: list[float] = []
    v_cos_l: list[float] = []
    q_ms = 0.0
    d_ms = 0.0

    for l_idx in range(len(sample.k_layers)):
        res = compress_kv_layer_sota(
            sample.k_layers[l_idx],
            sample.v_layers[l_idx],
            method=method,
            bits=bits,
            layer_idx=l_idx,
            seed=seed,
            compute_eff_cos=compute_eff_cos,
        )
        kh_all.append(res.k_hat_fp16)
        vh_all.append(res.v_hat_fp16)
        sketches.append(res.qjl_sketch)
        total_bytes += res.total_bytes
        k_bytes += res.k_bytes
        v_bytes += res.v_bytes
        k_cos_base_l.append(res.k_cosine_base)
        k_cos_eff_l.append(res.k_cosine_eff)
        v_cos_l.append(res.v_cosine)
        q_ms += res.quant_ms
        d_ms += res.dequant_ms

    stats_d = {
        "total_bytes": float(total_bytes),
        "k_bytes": float(k_bytes),
        "v_bytes": float(v_bytes),
        "k_cos_base": float(np.mean(k_cos_base_l)),
        "k_cos_eff": float(np.mean(k_cos_eff_l)),
        "v_cos": float(np.mean(v_cos_l)),
        "quant_ms": q_ms,
        "dequant_ms": d_ms,
    }
    return kh_all, vh_all, sketches, stats_d


def _eval_continuation_logits(
    model: Any,
    device: str,
    sample: CachedPrefillSample,
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
    sketches: list[QJLLayerSketch | None] | None,
) -> tuple[np.ndarray, Any]:
    import torch

    cache = _build_dynamic_cache(k_layers, v_layers, device)
    with qjl_attention_scope(model, sketches, device), torch.no_grad():
        c_out = model(sample.cont_ids, past_key_values=cache, use_cache=True)
    _sync_device(device)
    logits = torch.cat([sample.first_logits, c_out.logits[:, :-1, :]], dim=1)[0].float()
    targets = sample.cont_ids[0]
    per_tok_nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    return per_tok_nll.detach().cpu().numpy().astype(np.float64), logits.detach().cpu()


def _decode_ruler_greedy(
    tok: Any,
    model: Any,
    device: str,
    sample: CachedPrefillSample,
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
    sketches: list[QJLLayerSketch | None] | None,
) -> tuple[str, bool]:
    import torch

    max_new = int(sample.metadata["max_new_tokens"])
    cache = _build_dynamic_cache(k_layers, v_layers, device)
    next_tok = torch.argmax(sample.first_logits[0, -1], dim=-1).view(1, 1)
    generated: list[int] = [int(next_tok.item())]
    with qjl_attention_scope(model, sketches, device), torch.no_grad():
        for _ in range(max_new - 1):
            out = model(next_tok, past_key_values=cache, use_cache=True)
            next_tok = torch.argmax(out.logits[0, -1], dim=-1).view(1, 1)
            tid = int(next_tok.item())
            generated.append(tid)
            if tid == tok.eos_token_id:
                break
    text = tok.decode(generated, skip_special_tokens=True)
    hit = _check_ruler_hit(
        sample.task,
        text,
        str(sample.metadata["target"]),
        list(sample.metadata["distractors"]),
    )
    return text, hit


# ---------------------------------------------------------------------------
# Statistical tests (Wilcoxon signed-rank & exact binomial McNemar)
# ---------------------------------------------------------------------------


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 1.0
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def _exact_mcnemar(hits_a: list[int], hits_b: list[int]) -> dict[str, Any]:
    n10 = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 0 and b == 1)
    disc = n10 + n01
    p = 1.0 if disc == 0 else float(stats.binomtest(n10, disc, 0.5, alternative="two-sided").pvalue)
    return {"n10": n10, "n01": n01, "p": p}


# ---------------------------------------------------------------------------
# Full v1.2 SOTA Benchmark Runner (Suites A + B + C)
# ---------------------------------------------------------------------------


def run_kv_sota_v12_benchmark(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    parquet_path: Path = DEFAULT_WIKITEXT2_PARQUET,
    n_wt2_windows: int = 16,
    wt2_block_stride: int = 1024,
    wt2_prefill: int = 512,
    wt2_cont: int = 128,
    wt2_bit_widths: tuple[int, ...] = (4, 2, 1),
    n_ruler_per_task: int = 12,
    ruler_haystack_tokens: int = 1150,
    ruler_bit_widths: tuple[int, ...] = (4, 2),
    profile_tokens: int = 1024,
    profile_repeats: int = 5,
    seed: int = 20261222,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Suites A (WikiText-2), B (4-Task RULER), and C (latency/RAM profiling)."""
    import torch

    t_start = time.perf_counter()
    tok, model, device = load_local_model(model_id, local_files_only=True)
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
    arch = {
        "model_id": model_id,
        "architecture": str(cfg.architectures[0]) if cfg.architectures else "unknown",
        "num_hidden_layers": n_layers,
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_dim_per_token_layer": n_kv_heads * head_dim,
        "device": device,
        "dtype": "float16",
        "local_files_only": True,
        "qjl_attention_impl": _QJL_ATTN_NAME,
    }

    # Load official WikiText-2 test split
    wt2_text, wt2_source_meta = load_wikitext2_test_text(parquet_path)
    pre_windows, cont_windows, wt2_window_meta = build_wikitext2_windows(
        tok,
        wt2_text,
        n_windows=n_wt2_windows,
        block_stride=wt2_block_stride,
        prefill_len=wt2_prefill,
        cont_len=wt2_cont,
    )

    if verbose:
        print(
            f"[Suite A] Prefilling {n_wt2_windows} WikiText-2 windows "
            f"({wt2_prefill}+{wt2_cont} tok, pool sha256={wt2_window_meta['token_pool_sha256'][:12]}...)...",
            flush=True,
        )

    wt2_samples: list[CachedPrefillSample] = []
    ref_nll_list: list[np.ndarray] = []
    ref_logits_list: list[Any] = []
    fp16_total_bytes = 0
    for wi, (pre_ids, cont_ids) in enumerate(zip(pre_windows, cont_windows, strict=True)):
        s = _prefill_token_ids(
            model,
            device,
            pre_ids,
            cont_ids,
            sample_id=f"wt2_{wi:02d}",
            task="wikitext2_test",
        )
        nll_ref, logits_ref = _eval_continuation_logits(
            model, device, s, s.k_layers, s.v_layers, None
        )
        fp16_total_bytes += sum(
            int(k.nbytes + v.nbytes) for k, v in zip(s.k_layers, s.v_layers, strict=True)
        )
        wt2_samples.append(s)
        ref_nll_list.append(nll_ref)
        ref_logits_list.append(logits_ref)

    # Layer 0..27 DC mean-energy diagnostic
    k_mean_fracs: list[float] = []
    v_mean_fracs: list[float] = []
    for l_idx in range(n_layers):
        km: list[float] = []
        vm: list[float] = []
        for s in wt2_samples[:4]:
            kf = s.k_layers[l_idx].astype(np.float32)
            vf = s.v_layers[l_idx].astype(np.float32)
            km.append(float((kf.mean(axis=1) ** 2).sum() / max((kf**2).mean(axis=1).sum(), 1e-12)))
            vm.append(float((vf.mean(axis=1) ** 2).sum() / max((vf**2).mean(axis=1).sum(), 1e-12)))
        k_mean_fracs.append(float(np.mean(km)))
        v_mean_fracs.append(float(np.mean(vm)))

    fp16_tok_nll = np.concatenate(ref_nll_list)
    fp16_ppl = float(math.exp(float(np.mean(fp16_tok_nll))))
    fp16_summary = {
        "effective_bits_per_dim": 16.0,
        "compression_ratio_vs_fp16": 1.0,
        "total_kv_mb": round(fp16_total_bytes / (1024 * 1024), 4),
        "mean_kv_mb_per_window": round(fp16_total_bytes / n_wt2_windows / (1024 * 1024), 4),
        "mean_nll": round(float(np.mean(fp16_tok_nll)), 6),
        "ppl": round(fp16_ppl, 4),
        "delta_ppl_vs_fp16": 0.0,
        "mean_kl_vs_fp16": 0.0,
        "mean_k_cosine_base": 1.0,
        "mean_k_cosine_eff": 1.0,
        "mean_v_cosine": 1.0,
    }
    if verbose:
        print(
            f"  FP16 oracle: PPL={fp16_ppl:.4f} ({len(fp16_tok_nll)} cont tok, "
            f"K_L0_DC={k_mean_fracs[0]:.4f}, K_med_DC={float(np.median(k_mean_fracs)):.4f})",
            flush=True,
        )

    # Precompute reference softmax & log_softmax once per window
    ref_p_list = [torch.softmax(lg, dim=-1) for lg in ref_logits_list]
    ref_logp_list = [torch.log_softmax(lg, dim=-1) for lg in ref_logits_list]

    wt2_by_bits: dict[str, Any] = {}
    for bits in wt2_bit_widths:
        lbl = f"{16 // bits}x_{bits}bit"
        raw: dict[str, dict[str, np.ndarray]] = {}
        summaries: dict[str, Any] = {"fp16_oracle": dict(fp16_summary)}
        for method in SOTA_METHODS_ORDERED:
            tok_nlls: list[np.ndarray] = []
            tok_kls: list[np.ndarray] = []
            win_nlls: list[float] = []
            win_kls: list[float] = []
            win_kcb: list[float] = []
            win_kce: list[float] = []
            win_vc: list[float] = []
            bytes_m = 0
            k_bytes_m = 0
            v_bytes_m = 0

            for wi, s in enumerate(wt2_samples):
                kh, vh, sketches, st = _compress_sample(
                    s, method=method, bits=bits, seed=seed, compute_eff_cos=True
                )
                nll_q, logits_q = _eval_continuation_logits(model, device, s, kh, vh, sketches)
                log_q = torch.log_softmax(logits_q, dim=-1)
                kl_vec = (
                    torch.clamp(
                        torch.sum(ref_p_list[wi] * (ref_logp_list[wi] - log_q), dim=-1),
                        min=0.0,
                    )
                    .numpy()
                    .astype(np.float64)
                )
                tok_nlls.append(nll_q)
                tok_kls.append(kl_vec)
                win_nlls.append(float(np.mean(nll_q)))
                win_kls.append(float(np.mean(kl_vec)))
                win_kcb.append(st["k_cos_base"])
                win_kce.append(st["k_cos_eff"])
                win_vc.append(st["v_cos"])
                bytes_m += int(st["total_bytes"])
                k_bytes_m += int(st["k_bytes"])
                v_bytes_m += int(st["v_bytes"])

            all_nll = np.concatenate(tok_nlls)
            all_kl = np.concatenate(tok_kls)
            mean_nll = float(np.mean(all_nll))
            ppl = float(math.exp(min(mean_nll, 30.0)))
            eff_bpd = (bytes_m * 8.0) / (fp16_total_bytes / 2.0)
            k_eff_bpd = (k_bytes_m * 8.0) / (fp16_total_bytes / 4.0)
            v_eff_bpd = (v_bytes_m * 8.0) / (fp16_total_bytes / 4.0)
            raw[method] = {
                "tok_nll": all_nll,
                "tok_kl": all_kl,
                "win_nll": np.asarray(win_nlls, dtype=np.float64),
                "win_kl": np.asarray(win_kls, dtype=np.float64),
                "win_kcb": np.asarray(win_kcb, dtype=np.float64),
                "win_kce": np.asarray(win_kce, dtype=np.float64),
                "win_vc": np.asarray(win_vc, dtype=np.float64),
            }
            summaries[method] = {
                "nominal_bits_per_dim": float(bits),
                "effective_bits_per_dim": round(float(eff_bpd), 4),
                "k_effective_bpd": round(float(k_eff_bpd), 4),
                "v_effective_bpd": round(float(v_eff_bpd), 4),
                "compression_ratio_vs_fp16": round(float(fp16_total_bytes / bytes_m), 4),
                "total_kv_mb": round(bytes_m / (1024 * 1024), 4),
                "mean_kv_mb_per_window": round(bytes_m / n_wt2_windows / (1024 * 1024), 4),
                "mean_nll": round(mean_nll, 6),
                "ppl": round(ppl, 4),
                "delta_ppl_vs_fp16": round(ppl - fp16_ppl, 4),
                "mean_kl_vs_fp16": round(float(np.mean(all_kl)), 6),
                "mean_k_cosine_base": round(float(np.mean(win_kcb)), 6),
                "mean_k_cosine_eff": round(float(np.mean(win_kce)), 6),
                "mean_v_cosine": round(float(np.mean(win_vc)), 6),
                "uses_qjl_asym_hook": method in QJL_METHODS,
                "per_window_ppl": [round(float(math.exp(min(v, 30.0))), 4) for v in win_nlls],
                "per_window_kl": [round(float(v), 6) for v in win_kls],
            }

        # Paired two-sided Wilcoxon tests for BOTH PinForge variants vs every SOTA baseline
        for pf_key in ("pinforge_quasiquant_v12", "pinforge_v12_qjl_hybrid"):
            pf_r = raw[pf_key]
            stat_field = f"vs_{pf_key}_wilcoxon"
            for method in SOTA_METHODS_ORDERED:
                if method == pf_key:
                    continue
                bm_r = raw[method]
                summaries[method][stat_field] = {
                    "p_nll_windows": _safe_wilcoxon(pf_r["win_nll"], bm_r["win_nll"]),
                    "p_kl_windows": _safe_wilcoxon(pf_r["win_kl"], bm_r["win_kl"]),
                    "p_nll_tokens": _safe_wilcoxon(pf_r["tok_nll"], bm_r["tok_nll"]),
                    "p_kl_tokens": _safe_wilcoxon(pf_r["tok_kl"], bm_r["tok_kl"]),
                    "p_kcos_eff_windows": _safe_wilcoxon(pf_r["win_kce"], bm_r["win_kce"]),
                    "p_vcos_windows": _safe_wilcoxon(pf_r["win_vc"], bm_r["win_vc"]),
                }

        wt2_by_bits[lbl] = summaries
        if verbose:
            print(f"\n[Suite A WikiText-2 @ {lbl}] (FP16 PPL={fp16_ppl:.4f})", flush=True)
            print(
                f"  {'Method':25s} {'bpd':>6s} {'Ratio':>6s} {'PPL':>9s} {'dPPL':>9s} "
                f"{'KL':>9s} {'Kbase':>6s} {'Keff':>6s} {'Vcos':>6s} {'p(KL_tok vs PFv12)':>18s}",
                flush=True,
            )
            for m in ALL_METHODS_WITH_ORACLE:
                r = summaries[m]
                pv = r.get("vs_pinforge_quasiquant_v12_wilcoxon", {}).get("p_kl_tokens")
                ps = "-" if pv is None else f"{pv:.2e}"
                print(
                    f"  {m:25s} {r['effective_bits_per_dim']:6.3f} "
                    f"{r['compression_ratio_vs_fp16']:5.2f}x {r['ppl']:9.4f} "
                    f"{r['delta_ppl_vs_fp16']:+9.4f} {r['mean_kl_vs_fp16']:9.5f} "
                    f"{r['mean_k_cosine_base']:6.4f} {r['mean_k_cosine_eff']:6.4f} "
                    f"{r['mean_v_cosine']:6.4f} {ps:>18s}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Suite B: Official 4-Task RULER Long-Context Suite (48 live prompts)
    # ------------------------------------------------------------------
    ruler_specs = build_ruler_suite_prompts(
        tok,
        wt2_text,
        n_per_task=n_ruler_per_task,
        seed=seed,
        haystack_tokens=ruler_haystack_tokens,
    )
    ruler_samples: dict[str, list[CachedPrefillSample]] = {}
    ruler_fp16_hits: dict[str, list[int]] = {}
    all_lens: list[int] = []

    if verbose:
        print(
            f"\n[Suite B] Prefilling 4-Task RULER ({n_ruler_per_task}/task = "
            f"{4 * n_ruler_per_task} live prompts)...",
            flush=True,
        )
    for task_name, specs in ruler_specs.items():
        t_samples: list[CachedPrefillSample] = []
        t_hits: list[int] = []
        for sp in specs:
            ids = tok(sp["prompt"], return_tensors="pt").input_ids[0].tolist()
            all_lens.append(len(ids))
            s = _prefill_token_ids(
                model,
                device,
                ids,
                None,
                sample_id=sp["sample_id"],
                task=task_name,
                metadata={
                    "target": sp["target"],
                    "distractors": sp["distractors"],
                    "depth_fraction": sp["depth_fraction"],
                    "max_new_tokens": sp["max_new_tokens"],
                },
            )
            _, hit = _decode_ruler_greedy(tok, model, device, s, s.k_layers, s.v_layers, None)
            t_samples.append(s)
            t_hits.append(1 if hit else 0)
        ruler_samples[task_name] = t_samples
        ruler_fp16_hits[task_name] = t_hits
        if verbose:
            t_lens = [x.prefill_len for x in t_samples]
            print(
                f"  FP16 {task_name:14s}: {sum(t_hits):2d}/{len(t_hits)} "
                f"({np.mean(t_hits) * 100:5.1f}%) len={min(t_lens)}..{max(t_lens)} tok",
                flush=True,
            )

    fp16_all_hits = [h for t in ruler_specs for h in ruler_fp16_hits[t]]
    ruler_by_bits: dict[str, Any] = {}
    for bits in ruler_bit_widths:
        lbl = f"{16 // bits}x_{bits}bit"
        method_all_hits: dict[str, list[int]] = {"fp16_oracle": list(fp16_all_hits)}
        method_task_hits: dict[str, dict[str, list[int]]] = {
            "fp16_oracle": {t: list(ruler_fp16_hits[t]) for t in ruler_specs}
        }
        entry: dict[str, Any] = {
            "fp16_oracle": {
                "per_task": {
                    t: {
                        "hits": int(sum(ruler_fp16_hits[t])),
                        "n": len(ruler_fp16_hits[t]),
                        "accuracy": round(float(np.mean(ruler_fp16_hits[t])), 4),
                    }
                    for t in ruler_specs
                },
                "overall_hits": int(sum(fp16_all_hits)),
                "overall_n": len(fp16_all_hits),
                "overall_accuracy": round(float(np.mean(fp16_all_hits)), 4),
            }
        }
        for method in SOTA_METHODS_ORDERED:
            t_hits_map: dict[str, list[int]] = {}
            flat_hits: list[int] = []
            per_task_summary: dict[str, Any] = {}
            for task_name, t_samples in ruler_samples.items():
                mh: list[int] = []
                for s in t_samples:
                    kh, vh, sketches, _ = _compress_sample(
                        s, method=method, bits=bits, seed=seed, compute_eff_cos=False
                    )
                    _, hit = _decode_ruler_greedy(tok, model, device, s, kh, vh, sketches)
                    mh.append(1 if hit else 0)
                t_hits_map[task_name] = mh
                flat_hits.extend(mh)
                per_task_summary[task_name] = {
                    "hits": int(sum(mh)),
                    "n": len(mh),
                    "accuracy": round(float(np.mean(mh)), 4),
                    "hits_per_prompt": mh,
                }
            method_all_hits[method] = flat_hits
            method_task_hits[method] = t_hits_map
            entry[method] = {
                "per_task": per_task_summary,
                "overall_hits": int(sum(flat_hits)),
                "overall_n": len(flat_hits),
                "overall_accuracy": round(float(np.mean(flat_hits)), 4),
                "uses_qjl_asym_hook": method in QJL_METHODS,
            }

        # Exact binomial McNemar p-values (overall n=48 and per-task n=12) for both PinForge variants
        for pf_key in ("pinforge_quasiquant_v12", "pinforge_v12_qjl_hybrid"):
            field = f"vs_{pf_key}_mcnemar"
            for method in SOTA_METHODS_ORDERED:
                if method == pf_key:
                    continue
                entry[method][field] = {
                    "overall": _exact_mcnemar(method_all_hits[pf_key], method_all_hits[method]),
                    "per_task": {
                        t: _exact_mcnemar(
                            method_task_hits[pf_key][t], method_task_hits[method][t]
                        )
                        for t in ruler_specs
                    },
                }

        ruler_by_bits[lbl] = entry
        if verbose:
            print(f"\n[Suite B RULER @ {lbl}]", flush=True)
            print(
                f"  {'Method':25s} {'S-NIAH':>8s} {'MK-NIAH':>8s} {'VT':>8s} "
                f"{'FWE':>8s} {'AVG':>7s} {'p_mc(vs PFv12)':>14s}",
                flush=True,
            )
            for m in ALL_METHODS_WITH_ORACLE:
                em = entry[m]
                pt = em["per_task"]
                pm = em.get("vs_pinforge_quasiquant_v12_mcnemar", {}).get("overall", {}).get("p")
                ps = "-" if pm is None else f"{pm:.4f}"
                print(
                    f"  {m:25s} "
                    f"{pt['ruler_s_niah']['accuracy']*100:7.1f}% "
                    f"{pt['ruler_mk_niah']['accuracy']*100:7.1f}% "
                    f"{pt['ruler_vt']['accuracy']*100:7.1f}% "
                    f"{pt['ruler_fwe']['accuracy']*100:7.1f}% "
                    f"{em['overall_accuracy']*100:6.1f}% {ps:>14s}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Suite C: Real Quant/Dequant Latency & RAM Profile (1,024 tok, 28 layers)
    # ------------------------------------------------------------------
    if verbose:
        print(
            f"\n[Suite C] Profiling quant/dequant latency & RAM at {profile_tokens} tok "
            f"x {n_layers} layers (median of {profile_repeats})...",
            flush=True,
        )
    prof_ids = pre_windows[0] + cont_windows[0]
    while len(prof_ids) < profile_tokens:
        prof_ids = prof_ids + pre_windows[min(1, len(pre_windows) - 1)]
    prof_ids = prof_ids[:profile_tokens]
    prof_sample = _prefill_token_ids(
        model, device, prof_ids, None, sample_id="profile_1024", task="profile"
    )
    fp16_prof_bytes = sum(
        int(k.nbytes + v.nbytes)
        for k, v in zip(prof_sample.k_layers, prof_sample.v_layers, strict=True)
    )
    profile_results: dict[str, Any] = {
        "context_tokens": profile_tokens,
        "num_layers": n_layers,
        "repeats": profile_repeats,
        "fp16_kv_ram_mb": round(fp16_prof_bytes / (1024 * 1024), 4),
        "by_bit_width": {},
    }
    for bits in (4, 2):
        lbl = f"{16 // bits}x_{bits}bit"
        rows_p: dict[str, Any] = {}
        for method in ALL_METHODS_WITH_ORACLE:
            if method == "fp16_oracle":
                rows_p[method] = {
                    "kv_ram_mb": round(fp16_prof_bytes / (1024 * 1024), 4),
                    "effective_bpd": 16.0,
                    "ratio_vs_fp16": 1.0,
                    "quant_ms": 0.0,
                    "dequant_ms": 0.0,
                    "total_ms": 0.0,
                }
                continue
            # Warmup
            _compress_sample(prof_sample, method=method, bits=bits, seed=seed, compute_eff_cos=False)
            q_runs: list[float] = []
            d_runs: list[float] = []
            b_total = 0
            for _ in range(profile_repeats):
                _, _, _, st = _compress_sample(
                    prof_sample, method=method, bits=bits, seed=seed, compute_eff_cos=False
                )
                q_runs.append(st["quant_ms"])
                d_runs.append(st["dequant_ms"])
                b_total = int(st["total_bytes"])
            q_med = float(np.median(q_runs))
            d_med = float(np.median(d_runs))
            rows_p[method] = {
                "kv_ram_mb": round(b_total / (1024 * 1024), 4),
                "ram_saved_pct": round((1.0 - b_total / fp16_prof_bytes) * 100.0, 2),
                "effective_bpd": round((b_total * 8.0) / (fp16_prof_bytes / 2.0), 4),
                "ratio_vs_fp16": round(fp16_prof_bytes / float(b_total), 4),
                "quant_ms": round(q_med, 2),
                "dequant_ms": round(d_med, 2),
                "total_ms": round(q_med + d_med, 2),
            }
        profile_results["by_bit_width"][lbl] = rows_p
        if verbose:
            print(f"  [Profile @ {lbl}]", flush=True)
            for m in ALL_METHODS_WITH_ORACLE:
                rp = rows_p[m]
                print(
                    f"    {m:25s} {rp['kv_ram_mb']:6.2f} MB ({rp['effective_bpd']:5.3f} bpd, "
                    f"{rp['ratio_vs_fp16']:5.2f}x) q={rp['quant_ms']:6.2f}ms "
                    f"dq={rp['dequant_ms']:6.2f}ms tot={rp['total_ms']:6.2f}ms",
                    flush=True,
                )

    return {
        "model": arch,
        "diagnostics": {
            "k_layer0_mean_energy_frac": round(k_mean_fracs[0], 4),
            "k_layer_mean_energy_median": round(float(np.median(k_mean_fracs)), 4),
            "v_layer0_mean_energy_frac": round(v_mean_fracs[0], 4),
            "v_layer_mean_energy_median": round(float(np.median(v_mean_fracs)), 4),
            "k_mean_energy_by_layer": [round(x, 4) for x in k_mean_fracs],
        },
        "suite_a_wikitext2": {
            "source": wt2_source_meta,
            "windowing": wt2_window_meta,
            "fp16_oracle": fp16_summary,
            "results_by_bit_width": wt2_by_bits,
        },
        "suite_b_ruler": {
            "tasks": list(ruler_specs.keys()),
            "n_prompts_per_task": n_ruler_per_task,
            "total_prompts": 4 * n_ruler_per_task,
            "min_prompt_tokens": int(min(all_lens)),
            "max_prompt_tokens": int(max(all_lens)),
            "mean_prompt_tokens": round(float(np.mean(all_lens)), 2),
            "results_by_bit_width": ruler_by_bits,
        },
        "suite_c_profile": profile_results,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }


__all__ = [
    "ALL_METHODS_WITH_ORACLE",
    "DEFAULT_MODEL_ID",
    "DEFAULT_WIKITEXT2_PARQUET",
    "QJL_METHODS",
    "SOTA_METHODS_ORDERED",
    "WIKITEXT2_PARQUET_URL",
    "build_ruler_suite_prompts",
    "build_wikitext2_windows",
    "compress_kv_layer_sota",
    "load_local_model",
    "load_wikitext2_test_text",
    "qjl_attention_scope",
    "run_kv_sota_v12_benchmark",
]
