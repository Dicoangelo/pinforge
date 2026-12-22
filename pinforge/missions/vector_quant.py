"""PinForge Mission #2: Vector and KV-cache compression (8x, 16x, 32x).

Implements strictly byte-matched packed uint8 codecs for:
- Baselines: sq_uniform, pca_sq8, pq_kmeans, jl_proj
- Evolved codec: PinForge-QuasiQuant (waterfill/fiblock spectral-tiered bit
  allocation + per-vector norm separation + staggered randomized orthogonal FWHT
  + Panter-Dite-initialized Gaussian Lloyd-Max quantization + RaBitQ/MMSE
  rescaling + fast transform-space asymmetric inner-product scoring)
- Ablations: quasiquant_zero_train (zero training/calibration) and
  quasiquant_no_fwht (spectral waterfilling without FWHT delocalization)

Every per-vector scale, norm, zero-point, and code index is packed literally
into a uint8 buffer of exact shape (N, budget_bytes) and verified before scoring.
"""

from __future__ import annotations

import heapq
import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import erf, erfc, ndtri

from pinforge.compiler import BenchmarkMission, CandidateSpec, EvalResult

_DB_RELATIVE_PATH = Path(".agent-core") / "storage" / "antigravity_vec.db"
_SQRT2 = float(np.sqrt(2.0))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))


# ---------------------------------------------------------------------------
# Bit packing (exact contiguous uint8 payload, zero wasted bits)
# ---------------------------------------------------------------------------


def _pack_nbits(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes in [0, 2^bits - 1] of shape (N, m) into a flat bit array.

    Returns a uint8 array of shape (N, m * bits) containing 0/1 bits in LSB-first order
    per code, ready to concatenate across tiers and pack via np.packbits.
    """
    n, m = codes.shape
    if m == 0:
        return np.empty((n, 0), dtype=np.uint8)
    if bits == 1:
        return codes.astype(np.uint8, copy=False)
    arr = codes.astype(np.uint16, copy=False) if bits > 8 else codes.astype(np.uint8, copy=False)
    out = np.empty((n, m, bits), dtype=np.uint8)
    for k in range(bits):
        out[:, :, k] = (arr >> k) & 1
    return out.reshape(n, m * bits)


def _unpack_nbits(bit_matrix: np.ndarray, bit_offset: int, count: int, bits: int) -> np.ndarray:
    """Unpack `count` codes of width `bits` from an (N, total_bits) 0/1 uint8 matrix."""
    n = bit_matrix.shape[0]
    if count == 0:
        return np.empty((n, 0), dtype=np.int32)
    if bits == 1:
        return bit_matrix[:, bit_offset : bit_offset + count].astype(np.int32, copy=False)
    sl = bit_matrix[:, bit_offset : bit_offset + count * bits].reshape(n, count, bits)
    out = sl[:, :, 0].astype(np.int32)
    for k in range(1, bits):
        out += sl[:, :, k].astype(np.int32) << k
    return out


def _quantize_thresholds(zn: np.ndarray, thresholds: np.ndarray, bits: int) -> np.ndarray:
    """Fast exact equivalent of np.searchsorted(thresholds, zn, side='left')."""
    if bits == 1:
        return (zn > thresholds[0]).astype(np.int32)
    if bits == 2:
        out = (zn > thresholds[0]).astype(np.int32)
        out += zn > thresholds[1]
        out += zn > thresholds[2]
        return out
    if bits == 3:
        out = (zn > thresholds[3]).astype(np.int32) << 2
        t1 = np.where(out > 0, thresholds[5], thresholds[1])
        hi1 = (zn > t1).astype(np.int32)
        out += hi1 << 1
        t0 = np.where(
            out == 0,
            thresholds[0],
            np.where(out == 2, thresholds[2], np.where(out == 4, thresholds[4], thresholds[6])),
        )
        out += zn > t0
        return out
    return np.searchsorted(thresholds, zn, side="left").astype(np.int32)


def _bytes_from_bit_parts(parts: list[np.ndarray], n_rows: int, payload_bytes: int) -> np.ndarray:
    """Concatenate per-tier 0/1 bit arrays and pack into exact (n_rows, payload_bytes) uint8."""
    total_bits = payload_bytes * 8
    if parts:
        bits_mat = np.concatenate(parts, axis=1)
    else:
        bits_mat = np.empty((n_rows, 0), dtype=np.uint8)
    if bits_mat.shape[1] > total_bits:
        raise ValueError(
            f"Packed bitstream ({bits_mat.shape[1]} bits) exceeds payload budget ({total_bits} bits)"
        )
    if bits_mat.shape[1] < total_bits:
        pad = np.zeros((n_rows, total_bits - bits_mat.shape[1]), dtype=np.uint8)
        bits_mat = np.concatenate([bits_mat, pad], axis=1)
    packed = np.packbits(bits_mat, axis=1, bitorder="little")
    assert packed.shape == (n_rows, payload_bytes)
    return packed


def _bits_from_packed_payload(payload: np.ndarray) -> np.ndarray:
    """Unpack (N, payload_bytes) uint8 array into (N, payload_bytes * 8) 0/1 uint8 array."""
    return np.unpackbits(payload, axis=1, bitorder="little")


# ---------------------------------------------------------------------------
# Exact Gaussian Lloyd-Max optimal non-uniform quantizer
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def lloyd_max_gaussian(bits: int, n_iter: int = 2000) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal Lloyd-Max centroids, thresholds, and MSE for N(0, 1).

    Uses Panter-Dite companding density N(0, 3) quantiles for initialization so
    even high-rate quantizers (b = 6..10) converge rapidly to near-theoretical SNR.
    """
    if bits < 1 or bits > 12:
        raise ValueError(f"Unsupported Lloyd-Max bit width: {bits}")
    levels = 1 << bits
    probs_init = (np.arange(levels, dtype=np.float64) + 0.5) / float(levels)
    # Panter-Dite optimal point density for Gaussian scales std by sqrt(3).
    c = np.sqrt(3.0) * ndtri(probs_init)
    if bits >= 9:
        # High-rate asymptotic initialization closely matches exact optimum and keeps runtime tiny.
        t = 0.5 * (c[:-1] + c[1:])
        edges = np.concatenate(([-np.inf], t, [np.inf]))
        probs = np.diff(0.5 * erfc(-edges / _SQRT2))
        mse = max(float(1.0 - np.sum(probs * (c**2))), 1e-12)
        return c.astype(np.float32), t.astype(np.float32), mse

    iters = n_iter if bits <= 6 else 400
    for _ in range(iters):
        t = 0.5 * (c[:-1] + c[1:])
        c_new = np.empty_like(c)

        # Left tail (-inf, t[0]]: E[Z | Z <= b] = -phi(b) / Phi(b)
        b0 = t[0]
        den0 = 0.5 * erfc(-b0 / _SQRT2)
        if den0 > 1e-300:
            c_new[0] = -(_INV_SQRT2PI * np.exp(-0.5 * b0 * b0)) / den0
        else:
            c_new[0] = b0 - 1.0 / max(-b0, 1.0)

        # Interior intervals [a, b]
        a = t[:-1]
        b = t[1:]
        phi_a = _INV_SQRT2PI * np.exp(-0.5 * a * a)
        phi_b = _INV_SQRT2PI * np.exp(-0.5 * b * b)
        den = 0.5 * (erf(b / _SQRT2) - erf(a / _SQRT2))
        safe = den > 1e-300
        c_new[1:-1] = np.where(
            safe,
            (phi_a - phi_b) / np.where(safe, den, 1.0),
            0.5 * (a + b),
        )

        # Right tail [t[-1], +inf): E[Z | Z >= a] = phi(a) / (1 - Phi(a))
        a_last = t[-1]
        den_last = 0.5 * erfc(a_last / _SQRT2)
        if den_last > 1e-300:
            c_new[-1] = (_INV_SQRT2PI * np.exp(-0.5 * a_last * a_last)) / den_last
        else:
            c_new[-1] = a_last + 1.0 / max(a_last, 1.0)

        delta = float(np.max(np.abs(c_new - c)))
        c = 0.5 * (c_new - c_new[::-1])
        if delta < 1e-11:
            break

    t = 0.5 * (c[:-1] + c[1:])
    edges = np.concatenate(([-np.inf], t, [np.inf]))
    probs = np.diff(0.5 * erfc(-edges / _SQRT2))
    mse = max(float(1.0 - np.sum(probs * (c**2))), 1e-12)
    return c.astype(np.float32), t.astype(np.float32), mse


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard orthogonal pre-conditioning (supports arbitrary dim d)
# ---------------------------------------------------------------------------


def _power2_segments(d: int) -> list[tuple[int, int]]:
    """Decompose dimension d into contiguous power-of-2 block ranges."""
    segs: list[tuple[int, int]] = []
    rem = d
    off = 0
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        segs.append((off, off + p))
        off += p
        rem -= p
    return segs


def _fwht_ortho_pow2(x: np.ndarray) -> np.ndarray:
    """Normalized orthogonal Walsh-Hadamard transform along axis=-1 (power-of-2)."""
    n, d = x.shape
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < d:
        yr = y.reshape(n, d // (2 * h), 2, h)
        a = yr[:, :, 0, :]
        b = yr[:, :, 1, :]
        tmp = a + b
        np.subtract(a, b, out=b)
        a[...] = tmp
        h *= 2
    y *= np.float32(1.0 / np.sqrt(d))
    return y


@dataclass(frozen=True)
class FWHTPlan:
    """Deterministic orthogonal transform plan composed of signs, perms, and block FWHT."""

    dim: int
    rounds: int
    signs: tuple[np.ndarray, ...]
    perms: tuple[np.ndarray | None, ...]
    inv_perms: tuple[np.ndarray | None, ...]
    segments: tuple[tuple[int, int], ...]

    @staticmethod
    def build(dim: int, rounds: int, seed: int) -> FWHTPlan:
        if rounds <= 0 or dim < 2:
            return FWHTPlan(dim=dim, rounds=0, signs=(), perms=(), inv_perms=(), segments=())
        rng = np.random.default_rng(seed)
        signs: list[np.ndarray] = []
        perms: list[np.ndarray | None] = []
        inv_perms: list[np.ndarray | None] = []
        for r in range(rounds):
            s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)
            signs.append(s)
            if r > 0:
                p = rng.permutation(dim)
                perms.append(p)
                inv_perms.append(np.argsort(p))
            else:
                perms.append(None)
                inv_perms.append(None)
        return FWHTPlan(
            dim=dim,
            rounds=rounds,
            signs=tuple(signs),
            perms=tuple(perms),
            inv_perms=tuple(inv_perms),
            segments=tuple(_power2_segments(dim)),
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply exact orthogonal Q x in O(d log d)."""
        if self.rounds <= 0:
            return x.astype(np.float32, copy=True)
        y = x.astype(np.float32, copy=True)
        for r in range(self.rounds):
            y *= self.signs[r]
            p = self.perms[r]
            if p is not None:
                y = y[:, p]
            for a, b in self.segments:
                if b - a > 1:
                    y[:, a:b] = _fwht_ortho_pow2(y[:, a:b])
        return y

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Apply exact orthogonal Q^T y in O(d log d)."""
        if self.rounds <= 0:
            return y.astype(np.float32, copy=True)
        x = y.astype(np.float32, copy=True)
        for r in range(self.rounds - 1, -1, -1):
            for a, b in self.segments:
                if b - a > 1:
                    x[:, a:b] = _fwht_ortho_pow2(x[:, a:b])
            ip = self.inv_perms[r]
            if ip is not None:
                x = x[:, ip]
            x *= self.signs[r]
        return x


# ---------------------------------------------------------------------------
# Datasets (public reproducible 1024-d KV + live antigravity_vec.db loader)
# ---------------------------------------------------------------------------


@dataclass
class QuantDataset:
    """Strictly disjoint train / val / test_queries / corpus embedding splits."""

    name: str
    dim: int
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_corpus: np.ndarray
    notes: str = ""
    source: str = "synthetic"
    is_unit_norm: bool = False


def make_synthetic_kv_dataset(
    *,
    seed: int = 20261222,
    n_train: int = 4000,
    n_val: int = 500,
    n_test: int = 1000,
    n_corpus: int = 10000,
    dim: int = 1024,
    n_clusters: int = 96,
    zipf_alpha: float = 0.40,
    n_outliers: int = 24,
    noise_scale: float = 0.65,
    df_t: float = 4.0,
    norm_sigma: float = 0.25,
) -> QuantDataset:
    """Generate anisotropic heavy-tailed multi-cluster embeddings matching LLM KV-caches.

    Features a Zipf singular spectrum, sparse outlier channels (5x-14x std),
    Student-t intra-cluster heavy tails, and log-normal vector norms.
    100% reproducible on any machine without external files.
    """
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
    ranks = np.arange(1, dim + 1, dtype=np.float32)
    spec = ranks ** (-zipf_alpha)
    spec /= np.sqrt(np.mean(spec**2))

    centers = (rng.standard_normal((n_clusters, dim)).astype(np.float32) * spec) @ q_mat.T
    outlier_count = min(n_outliers, dim)
    outlier_idx = rng.choice(dim, size=outlier_count, replace=False)
    outlier_scale = np.ones(dim, dtype=np.float32)
    outlier_scale[outlier_idx] = rng.uniform(5.0, 14.0, size=outlier_count).astype(np.float32)
    centers *= outlier_scale

    def _sample(n: int) -> np.ndarray:
        cid = rng.integers(0, n_clusters, size=n)
        noise = rng.standard_t(df=df_t, size=(n, dim)).astype(np.float32) * (noise_scale * spec)
        x = centers[cid] + (noise @ q_mat.T) * outlier_scale
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if norm_sigma > 0.0:
            target = rng.lognormal(mean=0.0, sigma=norm_sigma, size=(n, 1)).astype(np.float32)
        else:
            target = np.ones((n, 1), dtype=np.float32)
        return ((x / np.maximum(norms, 1e-8)) * target).astype(np.float32)

    return QuantDataset(
        name=f"synthetic_kv_{dim}d",
        dim=dim,
        X_train=_sample(n_train),
        X_val=_sample(n_val),
        X_test=_sample(n_test),
        X_corpus=_sample(n_corpus),
        notes=(
            f"Anisotropic multi-cluster (K={n_clusters}), Zipf alpha={zipf_alpha}, "
            f"{outlier_count} outlier channels (5x-14x), Student-t df={df_t}, "
            f"lognormal norm sigma={norm_sigma}."
        ),
        source="synthetic_reproducible",
        is_unit_norm=(norm_sigma == 0.0),
    )


def default_antigravity_db_path() -> Path:
    """Return home-relative path to the local embedding database (no hardcoded usernames)."""
    return Path.home() / _DB_RELATIVE_PATH


def load_antigravity_dataset(
    *,
    db_path: Path | None = None,
    seed: int = 20261222,
    n_train: int = 5000,
    n_val: int = 500,
    n_test: int = 1000,
    n_corpus: int = 20000,
    dense_only: bool = False,
) -> QuantDataset | None:
    """Load real embeddings from antigravity_vec.db without needing the vec0 extension.

    Returns None gracefully if the database file is absent.
    Discloses verbatim that vec_index_meta lists all-MiniLM-L6-v2 (384 active
    dims zero-padded in cols 384..1023 inside the float[1024] table).
    """
    path = Path(db_path) if db_path is not None else default_antigravity_db_path()
    if not path.is_file():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM vec_index_meta").fetchall())
        rows = con.execute(
            """
            SELECT c.validity, v.vectors
            FROM vec_findings_chunks c
            JOIN vec_findings_vector_chunks00 v ON c.chunk_id = v.rowid
            ORDER BY c.chunk_id
            """
        ).fetchall()
    finally:
        con.close()

    chunks: list[np.ndarray] = []
    for validity, blob in rows:
        arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, 1024)
        mask = np.unpackbits(np.frombuffer(validity, dtype=np.uint8), bitorder="little")[
            : len(arr)
        ].astype(bool)
        chunks.append(arr[mask])
    if not chunks:
        return None
    x_all = np.vstack(chunks).astype(np.float32, copy=False)
    total_available = len(x_all)
    needed = n_train + n_val + n_test + n_corpus
    if total_available < needed:
        raise ValueError(f"Requested {needed} disjoint vectors, database contains {total_available}")

    if dense_only:
        x_all = x_all[:, :384].copy()
        name = "antigravity_dense_384d"
        dim = 384
        notes = (
            f"Real {total_available} embeddings from antigravity_vec.db; vec_index_meta="
            f"{meta}. Unpadded active slice [:, :384] (exact dense 384-d unit-norm)."
        )
    else:
        name = "antigravity_raw_1024d"
        dim = 1024
        notes = (
            f"Real {total_available} raw float[1024] blobs from antigravity_vec.db; "
            f"vec_index_meta={meta}. Note: dims 0..383 are active all-MiniLM-L6-v2 "
            "unit-norm values and dims 384..1023 are zero-padded in the source table."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_available)
    i0 = 0
    x_tr = x_all[perm[i0 : i0 + n_train]].copy()
    i0 += n_train
    x_va = x_all[perm[i0 : i0 + n_val]].copy()
    i0 += n_val
    x_te = x_all[perm[i0 : i0 + n_test]].copy()
    i0 += n_test
    x_co = x_all[perm[i0 : i0 + n_corpus]].copy()

    return QuantDataset(
        name=name,
        dim=dim,
        X_train=x_tr,
        X_val=x_va,
        X_test=x_te,
        X_corpus=x_co,
        notes=notes,
        source="antigravity_vec.db",
        is_unit_norm=True,
    )


# ---------------------------------------------------------------------------
# Shared PCA & fast vectorized k-means helpers (train split ONLY)
# ---------------------------------------------------------------------------


@dataclass
class TrainPCABasis:
    """Cached PCA statistics computed strictly from X_train."""

    mean: np.ndarray
    vt: np.ndarray
    eigvar: np.ndarray
    unit_eigvar: np.ndarray
    dim: int

    @staticmethod
    def fit(x_train: np.ndarray) -> TrainPCABasis:
        mean = x_train.mean(axis=0).astype(np.float32)
        xc = (x_train - mean).astype(np.float32, copy=False)
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        n_tr, dim = x_train.shape
        eigvar_raw = (s**2) / float(max(n_tr - 1, 1))
        eigvar = np.zeros(dim, dtype=np.float32)
        eigvar[: len(eigvar_raw)] = eigvar_raw.astype(np.float32)
        vt_full = vt.astype(np.float32)
        # Unit-sphere residual variances for pre-quantization norm separation.
        y_tr = xc @ vt_full.T
        norms = np.linalg.norm(y_tr, axis=1, keepdims=True)
        u_tr = y_tr / np.maximum(norms, 1e-8)
        unit_ev = np.zeros(dim, dtype=np.float32)
        unit_ev[: len(eigvar_raw)] = np.mean(u_tr**2, axis=0).astype(np.float32)
        return TrainPCABasis(
            mean=mean,
            vt=vt_full,
            eigvar=eigvar,
            unit_eigvar=unit_ev,
            dim=dim,
        )


def _fast_kmeans(
    x: np.ndarray,
    k: int = 256,
    n_iter: int = 12,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic vectorized Lloyd k-means with empty-cluster reseeding."""
    rng = np.random.default_rng(seed)
    n, _ = x.shape
    if n <= k:
        out = np.zeros((k, x.shape[1]), dtype=np.float32)
        out[:n] = x
        return out
    # Fast randomized init avoids O(n*k*d) pure-Python k-means++ overhead.
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = x[init_idx].astype(np.float32, copy=True)
    x2 = np.sum(x * x, axis=1, keepdims=True)
    for _ in range(n_iter):
        c2 = np.sum(centroids * centroids, axis=1)[None, :]
        dists = x2 + c2 - 2.0 * (x @ centroids.T)
        labels = np.argmin(dists, axis=1)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        new_c = np.empty_like(centroids)
        for col in range(x.shape[1]):
            new_c[:, col] = np.bincount(labels, weights=x[:, col], minlength=k)
        non_empty = counts > 0
        new_c[non_empty] /= counts[non_empty, None]
        if not np.all(non_empty):
            empties = np.where(~non_empty)[0]
            new_c[empties] = x[rng.choice(n, size=len(empties), replace=False)]
        if np.allclose(new_c, centroids, atol=1e-6):
            centroids = new_c
            break
        centroids = new_c
    return centroids


# ---------------------------------------------------------------------------
# Baseline codecs (all packed literally into (N, budget_bytes) uint8)
# ---------------------------------------------------------------------------


def budget_bytes_for_ratio(dim: int, ratio: int) -> int:
    """Exact byte budget for float32 vector compression ratio (8, 16, 32)."""
    raw_bytes = dim * 4
    if raw_bytes % ratio != 0:
        raise ValueError(f"dim={dim} ({raw_bytes} B) not evenly divisible by ratio={ratio}")
    return raw_bytes // ratio


def encode_decode_score_sq_uniform(
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    budget_bytes: int,
) -> dict[str, Any]:
    """Per-vector min-max uniform scalar quantization (4b/2b with 4B header; 1b with 2B norm)."""
    n, d = x_corpus.shape
    bits = (budget_bytes * 8) // d
    if bits not in (1, 2, 4):
        raise ValueError(f"sq_uniform expects 1, 2, or 4 bits/dim, got {bits}")

    t0 = time.perf_counter()
    if bits == 1:
        header_b = 2
        n_kept = (budget_bytes - header_b) * 8
        xp = x_corpus[:, :n_kept]
        norms = np.linalg.norm(x_corpus, axis=1).astype(np.float16)
        signs = (xp >= 0.0).astype(np.uint8)
        payload = np.packbits(signs, axis=1, bitorder="little")
        header = norms.view(np.uint8).reshape(n, 2)
        packed = np.concatenate([header, payload], axis=1)
    else:
        header_b = 4
        n_kept = (budget_bytes - header_b) * (8 // bits)
        xp = x_corpus[:, :n_kept]
        lo = xp.min(axis=1).astype(np.float16)
        hi = xp.max(axis=1).astype(np.float16)
        lo_f = lo.astype(np.float32)[:, None]
        sc = np.maximum(hi.astype(np.float32)[:, None] - lo_f, 1e-8)
        levels = (1 << bits) - 1
        q = np.clip(np.round((xp - lo_f) / sc * levels), 0, levels).astype(np.uint32)
        payload = _bytes_from_bit_parts([_pack_nbits(q, bits)], n, budget_bytes - header_b)
        h_lo = lo.view(np.uint8).reshape(n, 2)
        h_hi = hi.view(np.uint8).reshape(n, 2)
        packed = np.concatenate([h_lo, h_hi, payload], axis=1)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

    # Decode and score strictly from packed uint8 bytes.
    tq = time.perf_counter()
    x_hat = np.zeros((n, d), dtype=np.float32)
    if bits == 1:
        norms_dec = packed[:, :2].copy().view(np.float16).reshape(n).astype(np.float32)
        bits_mat = _bits_from_packed_payload(packed[:, 2:])[:, :n_kept]
        x_hat[:, :n_kept] = np.where(bits_mat > 0, 1.0, -1.0).astype(np.float32) * (
            norms_dec[:, None] / np.sqrt(float(n_kept))
        )
    else:
        lo_d = packed[:, :2].copy().view(np.float16).reshape(n).astype(np.float32)[:, None]
        hi_d = packed[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)[:, None]
        sc_d = np.maximum(hi_d - lo_d, 1e-8)
        levels = (1 << bits) - 1
        bits_mat = _bits_from_packed_payload(packed[:, 4:])
        q_d = _unpack_nbits(bits_mat, 0, n_kept, bits).astype(np.float32)
        x_hat[:, :n_kept] = lo_d + (q_d / float(levels)) * sc_d
    est_ip = x_queries @ x_hat.T
    query_ms = (time.perf_counter() - tq) * 1000.0

    return {
        "name": "sq_uniform",
        "packed": packed,
        "x_hat": x_hat,
        "est_ip": est_ip,
        "encode_ms": encode_ms,
        "query_ms": query_ms,
        "bytes_per_vec": budget_bytes,
        "shared_state_bytes": 0,
        "header_bytes": header_b,
        "meta": {"bits_per_coord": bits, "coords_kept": n_kept},
    }


def encode_decode_score_pca_sq8(
    x_train: np.ndarray,
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    budget_bytes: int,
    pca: TrainPCABasis,
) -> dict[str, Any]:
    """Truncated PCA keeping top k = budget_bytes int8 components with train-calibrated scales."""
    n, d = x_corpus.shape
    k = min(budget_bytes, d)
    vk = pca.vt[:k]
    z_tr = (x_train - pca.mean) @ vk.T
    scales = np.maximum(np.quantile(np.abs(z_tr), 0.999, axis=0), 1e-8).astype(np.float32)

    t0 = time.perf_counter()
    z_co = (x_corpus - pca.mean) @ vk.T
    q = np.clip(np.round((z_co / scales) * 127.0), -127, 127).astype(np.int8)
    packed_i8 = q.view(np.uint8)
    if k < budget_bytes:
        pad = np.zeros((n, budget_bytes - k), dtype=np.uint8)
        packed = np.concatenate([packed_i8, pad], axis=1)
    else:
        packed = packed_i8.copy()
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

    # Asymmetric query scoring directly from packed int8 PCA codes.
    tq = time.perf_counter()
    q_proj = (x_queries @ vk.T) * (scales / np.float32(127.0))
    q_mu = x_queries @ pca.mean
    z_dec = packed[:, :k].copy().view(np.int8).astype(np.float32)
    est_ip = q_proj @ z_dec.T + q_mu[:, None]
    query_ms = (time.perf_counter() - tq) * 1000.0

    # Reconstruct for cosine fidelity metric (not billed to query_ms).
    x_hat = (z_dec * (scales / np.float32(127.0))) @ vk + pca.mean
    shared_bytes = int(pca.mean.nbytes + vk.nbytes + scales.nbytes)
    return {
        "name": "pca_sq8",
        "packed": packed,
        "x_hat": x_hat,
        "est_ip": est_ip,
        "encode_ms": encode_ms,
        "query_ms": query_ms,
        "bytes_per_vec": budget_bytes,
        "shared_state_bytes": shared_bytes,
        "header_bytes": 0,
        "meta": {"k_components": k},
    }


def fit_pq_codebooks(
    x_train: np.ndarray,
    budget_bytes: int,
    *,
    n_iter: int = 12,
    seed: int = 20261222,
) -> np.ndarray:
    """Train M = budget_bytes subspaces x 256 centroids strictly on X_train."""
    d = x_train.shape[1]
    m = budget_bytes
    if d % m != 0:
        raise ValueError(f"dim={d} not evenly divisible by PQ subspaces M={m}")
    sub = d // m
    codebooks = np.empty((m, 256, sub), dtype=np.float32)
    for j in range(m):
        a, b = j * sub, (j + 1) * sub
        codebooks[j] = _fast_kmeans(x_train[:, a:b], k=256, n_iter=n_iter, seed=seed + j)
    return codebooks


def encode_decode_score_pq_kmeans(
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    budget_bytes: int,
    codebooks: np.ndarray,
) -> dict[str, Any]:
    """Standard Product Quantization (M=budget_bytes x 256 centroids, native ADC LUT scoring)."""
    n, d = x_corpus.shape
    m, k, sub = codebooks.shape
    assert m == budget_bytes and k == 256 and m * sub == d

    t0 = time.perf_counter()
    packed = np.empty((n, m), dtype=np.uint8)
    for j in range(m):
        a, b = j * sub, (j + 1) * sub
        xb = x_corpus[:, a:b]
        cb = codebooks[j]
        x2 = np.sum(xb * xb, axis=1, keepdims=True)
        c2 = np.sum(cb * cb, axis=1)[None, :]
        packed[:, j] = np.argmin(x2 + c2 - 2.0 * (xb @ cb.T), axis=1).astype(np.uint8)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

    # Native asymmetric lookup table (LUT) inner-product scoring (query-chunked for low peak RAM).
    tq = time.perf_counter()
    n_q = len(x_queries)
    est_ip = np.zeros((n_q, n), dtype=np.float32)
    q_chunk = 200
    for q0 in range(0, n_q, q_chunk):
        q1 = min(q0 + q_chunk, n_q)
        q_blocks = x_queries[q0:q1].reshape(q1 - q0, m, sub)
        lut = np.einsum("qms,mks->qmk", q_blocks, codebooks, optimize=True).astype(np.float32)
        acc = est_ip[q0:q1]
        for j in range(m):
            acc += lut[:, j, packed[:, j]]
    query_ms = (time.perf_counter() - tq) * 1000.0

    # Reconstruct for cosine fidelity metric (not billed to query_ms).
    x_hat = np.empty((n, d), dtype=np.float32)
    for j in range(m):
        a, b = j * sub, (j + 1) * sub
        x_hat[:, a:b] = codebooks[j, packed[:, j]]

    return {
        "name": "pq_kmeans",
        "packed": packed,
        "x_hat": x_hat,
        "est_ip": est_ip,
        "encode_ms": encode_ms,
        "query_ms": query_ms,
        "bytes_per_vec": budget_bytes,
        "shared_state_bytes": int(codebooks.nbytes),
        "header_bytes": 0,
        "meta": {"subspaces_M": m, "sub_dim": sub, "centroids_per_subspace": 256},
    }


def encode_decode_score_jl_proj(
    x_train: np.ndarray,
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    budget_bytes: int,
    *,
    seed: int = 12345,
) -> dict[str, Any]:
    """Random Gaussian Johnson-Lindenstrauss projection quantized to int8 at exact byte budget."""
    n, d = x_corpus.shape
    rng = np.random.default_rng(seed)
    proj = (rng.standard_normal((d, budget_bytes)) / np.sqrt(float(budget_bytes))).astype(np.float32)
    z_tr = x_train @ proj
    scales = np.maximum(np.quantile(np.abs(z_tr), 0.999, axis=0), 1e-8).astype(np.float32)

    t0 = time.perf_counter()
    z_co = x_corpus @ proj
    q = np.clip(np.round((z_co / scales) * 127.0), -127, 127).astype(np.int8)
    packed = q.view(np.uint8).copy()
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

    tq = time.perf_counter()
    q_proj = (x_queries @ proj) * (scales / np.float32(127.0))
    z_dec = packed.copy().view(np.int8).astype(np.float32)
    est_ip = q_proj @ z_dec.T
    query_ms = (time.perf_counter() - tq) * 1000.0

    x_hat = (z_dec * (scales / np.float32(127.0))) @ proj.T
    return {
        "name": "jl_proj",
        "packed": packed,
        "x_hat": x_hat,
        "est_ip": est_ip,
        "encode_ms": encode_ms,
        "query_ms": query_ms,
        "bytes_per_vec": budget_bytes,
        "shared_state_bytes": int(scales.nbytes),  # proj matrix reproducible from 8B seed
        "header_bytes": 0,
        "meta": {"proj_dim": budget_bytes, "seed": seed},
    }


# ---------------------------------------------------------------------------
# PinForge-QuasiQuant codec (Waterfill / FibLock / Zero-Train + FWHT + LM)
# ---------------------------------------------------------------------------


def _allocate_waterfill_bits(
    eigvar: np.ndarray,
    total_bits: int,
    max_bit_width: int = 10,
) -> np.ndarray:
    """Greedy Shannon reverse-waterfilling bit allocation using exact Lloyd-Max D(b)."""
    d = len(eigvar)
    d_tab = {0: 1.0}
    for b in range(1, max_bit_width + 1):
        d_tab[b] = lloyd_max_gaussian(b)[2]
    bits = np.zeros(d, dtype=np.int32)
    heap: list[tuple[float, int, int]] = []
    for j in range(d):
        ev = float(eigvar[j])
        if ev > 1e-12:
            heap.append((-(d_tab[0] - d_tab[1]) * ev, j, 0))
    heapq.heapify(heap)
    used = 0
    while heap and used < total_bits:
        _, j, b = heapq.heappop(heap)
        if b != bits[j]:
            continue
        bits[j] = b + 1
        used += 1
        if b + 1 < max_bit_width:
            ng = (d_tab[b + 1] - d_tab[b + 2]) * float(eigvar[j])
            if ng > 0.0:
                heapq.heappush(heap, (-ng, j, b + 1))
    return bits


def _allocate_fiblock_bits(
    eigvar: np.ndarray,
    total_bits: int,
    n_top_pca_modes: int,
    top_bits: int,
    max_bit_width: int = 10,
) -> np.ndarray:
    """Fibonacci/spectral-tiered bit allocation: top-r modes high precision, tail waterfilled."""
    d = len(eigvar)
    bits = np.zeros(d, dtype=np.int32)
    tb = int(max(1, min(top_bits, max_bit_width)))
    active_dims = int(np.sum(eigvar > 1e-12))
    r_max = min(int(n_top_pca_modes), active_dims, total_bits // tb)
    if r_max > 0:
        bits[:r_max] = tb
    used = r_max * tb
    rem_bits = total_bits - used
    if rem_bits <= 0:
        return bits
    # Optional golden-ratio mid-tier and FWHT-delocalized residual tail.
    tail_ev = eigvar[r_max:]
    active_tail = int(np.sum(tail_ev > 1e-12))
    if active_tail == 0:
        return bits
    phi = 0.61803398875
    r_mid = int(round(r_max * phi))
    mid_b = max(1, tb // 2)
    if r_mid > 0 and mid_b < tb and rem_bits >= mid_b:
        r_mid = min(r_mid, active_tail, rem_bits // mid_b)
        if r_mid > 0 and mid_b >= 2:
            bits[r_max : r_max + r_mid] = mid_b
            rem_bits -= r_mid * mid_b
            r_start = r_max + r_mid
        else:
            r_start = r_max
    else:
        r_start = r_max

    rem_ev = eigvar[r_start:]
    active_rem = int(np.sum(rem_ev > 1e-12))
    if active_rem > 0 and rem_bits > 0:
        res_b = max(1, min(4, rem_bits // active_rem))
        n_res = min(active_rem, rem_bits // res_b)
        bits[r_start : r_start + n_res] = res_b
        leftover = rem_bits - n_res * res_b
        # Upgrade highest-variance tail coordinates by +1 bit using exact leftover bits.
        idx = r_start
        while leftover > 0 and idx < r_start + n_res:
            if bits[idx] < max_bit_width:
                bits[idx] += 1
                leftover -= 1
            idx += 1
    return bits


def _compute_rescale(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    true_norms: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Compute per-vector float16 scalar factor fitting in 2 bytes."""
    if mode == "mmse":
        dot = np.sum(y_true * y_hat, axis=1)
        hn2 = np.sum(y_hat * y_hat, axis=1)
        scale = dot / np.maximum(hn2, 1e-10)
    elif mode == "unbiased":
        # RaBitQ unbiased inner-product scaling: E[<q, scale * y_hat>] = <q, y>
        dot = np.sum(y_true * y_hat, axis=1)
        scale = (true_norms * true_norms) / np.maximum(dot, 1e-10)
    elif mode == "norm":
        scale = true_norms
    elif mode == "unit_norm":
        hn = np.linalg.norm(y_hat, axis=1)
        scale = true_norms / np.maximum(hn, 1e-10)
    else:
        raise ValueError(f"Unknown rescale mode: {mode}")
    return np.clip(scale, 0.0, 64.0).astype(np.float16)


def encode_decode_score_quasiquant(
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    budget_bytes: int,
    *,
    mechanism_family: str = "quasiquant_waterfill",
    params: dict[str, Any] | None = None,
    pca: TrainPCABasis | None = None,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Encode into exact (N, budget_bytes) uint8 and score asymmetrically in transform space."""
    cfg = {
        "n_top_pca_modes": 64,
        "top_bits": 6,
        "fwht_rounds": 2,
        "lloyd_max_beta": 1.0,
        "unbiased_rescale": "mmse",
        "max_bit_width": 10,
        "use_centering": True,
        "pre_norm": True,
    }
    if params:
        cfg.update(params)

    n, d = x_corpus.shape
    rescale_mode = str(cfg["unbiased_rescale"])
    fwht_rounds = int(cfg["fwht_rounds"])
    beta = float(cfg["lloyd_max_beta"])
    max_b = int(cfg["max_bit_width"])
    use_centering = bool(cfg["use_centering"]) and (mechanism_family != "quasiquant_zero_train")
    pre_norm = bool(cfg["pre_norm"]) and (rescale_mode != "none")
    header_b = 0 if rescale_mode == "none" else 2
    payload_bytes = budget_bytes - header_b
    total_bits = payload_bytes * 8

    # Zero-training path: zero PCA basis, works cold on streaming KV-caches.
    if mechanism_family == "quasiquant_zero_train":
        bits_w = max(1, (budget_bytes * 8) // d)
        bits_w = min(bits_w, max_b)
        n_kept = min(d, total_bits // bits_w)
        plan = FWHTPlan.build(d, max(fwht_rounds, 1), seed=seed + 777)
        c, t, _ = lloyd_max_gaussian(bits_w)
        c_scaled = c * np.float32(beta)
        t_scaled = t * np.float32(beta)

        t0 = time.perf_counter()
        y_co = plan.forward(x_corpus)
        norms = np.linalg.norm(y_co, axis=1)
        yn = (y_co / np.maximum(norms[:, None], 1e-8)) * np.float32(np.sqrt(d))
        codes = _quantize_thresholds(yn[:, :n_kept], t_scaled, bits_w).astype(np.uint32)
        if header_b == 2:
            y_hat = np.zeros_like(y_co)
            y_hat[:, :n_kept] = c_scaled[codes] * np.float32(1.0 / np.sqrt(d))
            scale_h = _compute_rescale(y_co, y_hat, norms, rescale_mode)
            header = scale_h.view(np.uint8).reshape(n, 2)
            payload = _bytes_from_bit_parts([_pack_nbits(codes, bits_w)], n, payload_bytes)
            packed = np.concatenate([header, payload], axis=1)
        else:
            packed = _bytes_from_bit_parts([_pack_nbits(codes, bits_w)], n, payload_bytes)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

        # Asymmetric transform-space scoring directly from packed uint8.
        tq = time.perf_counter()
        q_rot = plan.forward(x_queries)[:, :n_kept]
        if header_b == 2:
            scales_d = packed[:, :2].copy().view(np.float16).reshape(n).astype(np.float32)
            bits_mat = _bits_from_packed_payload(packed[:, 2:])
        else:
            scales_d = np.ones(n, dtype=np.float32)
            bits_mat = _bits_from_packed_payload(packed)
        codes_d = _unpack_nbits(bits_mat, 0, n_kept, bits_w)
        z_dec = c_scaled[codes_d] * np.float32(1.0 / np.sqrt(d))
        est_ip = (q_rot @ z_dec.T) * scales_d[None, :]
        query_ms = (time.perf_counter() - tq) * 1000.0

        y_dec_full = np.zeros((n, d), dtype=np.float32)
        y_dec_full[:, :n_kept] = z_dec * scales_d[:, None]
        x_hat = plan.inverse(y_dec_full)
        return {
            "name": mechanism_family,
            "packed": packed,
            "x_hat": x_hat,
            "est_ip": est_ip,
            "encode_ms": encode_ms,
            "query_ms": query_ms,
            "bytes_per_vec": budget_bytes,
            "shared_state_bytes": 0,
            "header_bytes": header_b,
            "meta": {
                "bits_per_coord": bits_w,
                "coords_kept": n_kept,
                "fwht_rounds": max(fwht_rounds, 1),
                "rescale": rescale_mode,
                "beta": beta,
            },
        }

    # Spectral-tiered PinForge-QuasiQuant (requires train PCA basis).
    if pca is None:
        raise ValueError(f"{mechanism_family} requires a fitted TrainPCABasis")
    mu = pca.mean if use_centering else np.zeros(d, dtype=np.float32)
    ev = pca.unit_eigvar if pre_norm else pca.eigvar

    if mechanism_family == "quasiquant_fiblock":
        bit_alloc = _allocate_fiblock_bits(
            ev,
            total_bits=total_bits,
            n_top_pca_modes=int(cfg["n_top_pca_modes"]),
            top_bits=int(cfg["top_bits"]),
            max_bit_width=max_b,
        )
    elif mechanism_family in ("quasiquant_waterfill", "quasiquant_no_fwht"):
        bit_alloc = _allocate_waterfill_bits(ev, total_bits=total_bits, max_bit_width=max_b)
    else:
        raise ValueError(f"Unknown mechanism_family: {mechanism_family}")

    if mechanism_family == "quasiquant_no_fwht":
        fwht_rounds = 0

    active_idx = np.where(bit_alloc > 0)[0]
    n_active = len(active_idx)
    v_act = pca.vt[active_idx]
    tier_specs: list[tuple[int, np.ndarray, FWHTPlan | None, float, np.ndarray, np.ndarray]] = []
    # Map global active positions to local 0..n_active-1 positions.
    local_bits = bit_alloc[active_idx]
    for b in sorted(set(local_bits.tolist())):
        loc = np.where(local_bits == b)[0]
        g_idx = active_idx[loc]
        c_b, t_b, _ = lloyd_max_gaussian(b)
        if fwht_rounds > 0 and len(loc) >= 8:
            plan = FWHTPlan.build(len(loc), fwht_rounds, seed=seed + 1000 + b * 31)
            s_tier = float(np.sqrt(max(float(np.mean(ev[g_idx])), 1e-12))) * beta
        else:
            plan = None
            s_tier = 1.0
        std_vec = np.sqrt(np.maximum(ev[g_idx], 1e-12)).astype(np.float32) * np.float32(beta)
        tier_specs.append((b, loc, plan, s_tier, c_b, t_b))
    tier_stds = [
        np.sqrt(np.maximum(ev[active_idx[loc]], 1e-12)).astype(np.float32) * np.float32(beta)
        for (_, loc, _, _, _, _) in tier_specs
    ]

    # Encode strictly into (n, budget_bytes) uint8.
    t0 = time.perf_counter()
    y_full = (x_corpus - mu) @ pca.vt.T if header_b == 2 and rescale_mode != "norm" else None
    y_act = (x_corpus - mu) @ v_act.T
    if header_b == 2 and rescale_mode == "norm" and pre_norm:
        true_norms = np.linalg.norm(x_corpus - mu, axis=1)
    elif y_full is not None:
        true_norms = np.linalg.norm(y_full, axis=1)
    else:
        true_norms = np.linalg.norm(x_corpus - mu, axis=1)

    u_act = (y_act / np.maximum(true_norms[:, None], 1e-8)) if pre_norm else y_act
    bit_parts: list[np.ndarray] = []
    # Accumulate dot(y_act, u_hat_act) and ||u_hat_act||^2 directly in orthogonal
    # transform space (zero inverse FWHT calls needed during encoding!).
    dot_acc = np.zeros(n, dtype=np.float32) if header_b == 2 and rescale_mode != "norm" else None
    hn2_acc = np.zeros(n, dtype=np.float32) if header_b == 2 and rescale_mode != "norm" else None
    for (b, loc, plan, s_tier, c_b, t_b), std_vec in zip(tier_specs, tier_stds, strict=True):
        ub = u_act[:, loc]
        if plan is not None:
            zb = plan.forward(ub)
            s_t = np.float32(max(s_tier, 1e-8))
            codes = _quantize_thresholds(zb / s_t, t_b, b).astype(np.uint32)
            if dot_acc is not None and hn2_acc is not None:
                z_hat = c_b[codes] * s_t
                dot_acc += np.sum(zb * z_hat, axis=1)
                hn2_acc += np.sum(z_hat * z_hat, axis=1)
        else:
            codes = _quantize_thresholds(ub / std_vec, t_b, b).astype(np.uint32)
            if dot_acc is not None and hn2_acc is not None:
                u_hat = c_b[codes] * std_vec
                dot_acc += np.sum(ub * u_hat, axis=1)
                hn2_acc += np.sum(u_hat * u_hat, axis=1)
        bit_parts.append(_pack_nbits(codes, b))

    payload = _bytes_from_bit_parts(bit_parts, n, payload_bytes)
    if header_b == 2:
        if rescale_mode == "norm":
            scale_h = np.clip(true_norms, 0.0, 64.0).astype(np.float16)
        else:
            assert dot_acc is not None and hn2_acc is not None
            # When pre_norm=True, y_act = true_norms * u_act so dot(y_act, u_hat) = true_norms * dot_acc.
            dot_y = (dot_acc * true_norms) if pre_norm else dot_acc
            if rescale_mode == "mmse":
                sc = dot_y / np.maximum(hn2_acc, 1e-10)
            elif rescale_mode == "unbiased":
                sc = (true_norms * true_norms) / np.maximum(dot_y, 1e-10)
            elif rescale_mode == "unit_norm":
                sc = true_norms / np.maximum(np.sqrt(hn2_acc), 1e-10)
            else:
                raise ValueError(f"Unknown rescale mode: {rescale_mode}")
            scale_h = np.clip(sc, 0.0, 64.0).astype(np.float16)
        header = scale_h.view(np.uint8).reshape(n, 2)
        packed = np.concatenate([header, payload], axis=1)
    else:
        packed = payload
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert packed.shape == (n, budget_bytes) and packed.dtype == np.uint8

    # Fast asymmetric transform-space inner-product scoring (zero inverse FWHT on corpus).
    tq = time.perf_counter()
    q_act = x_queries @ v_act.T
    q_mu = x_queries @ mu if use_centering else np.zeros(len(x_queries), dtype=np.float32)
    if header_b == 2:
        scales_d = packed[:, :2].copy().view(np.float16).reshape(n).astype(np.float32)
        bits_mat = _bits_from_packed_payload(packed[:, 2:])
    else:
        scales_d = np.ones(n, dtype=np.float32)
        bits_mat = _bits_from_packed_payload(packed)

    raw_dot = np.zeros((len(x_queries), n), dtype=np.float32)
    bit_off = 0
    # Also accumulate u_dec_act once for cosine reconstruction metric outside query_ms.
    u_dec_chunks: list[tuple[np.ndarray, FWHTPlan | None, np.ndarray]] = []
    for (b, loc, plan, s_tier, c_b, _), std_vec in zip(tier_specs, tier_stds, strict=True):
        m = len(loc)
        codes_d = _unpack_nbits(bits_mat, bit_off, m, b)
        bit_off += m * b
        if plan is not None:
            q_tier = plan.forward(q_act[:, loc])
            z_tier = c_b[codes_d] * np.float32(s_tier)
            raw_dot += q_tier @ z_tier.T
            u_dec_chunks.append((loc, plan, z_tier))
        else:
            q_tier = q_act[:, loc] * std_vec
            raw_dot += q_tier @ c_b[codes_d].T
            u_dec_chunks.append((loc, None, c_b[codes_d] * std_vec))
    est_ip = raw_dot * scales_d[None, :] + q_mu[:, None]
    query_ms = (time.perf_counter() - tq) * 1000.0

    # Full vector reconstruction (used solely to report cosine reconstruction fidelity).
    u_dec_act = np.zeros((n, n_active), dtype=np.float32)
    for loc, plan, vals in u_dec_chunks:
        u_dec_act[:, loc] = plan.inverse(vals) if plan is not None else vals
    x_hat = (u_dec_act * scales_d[:, None]) @ v_act + mu

    bit_hist = {int(b): int(np.sum(bit_alloc == b)) for b in sorted(set(bit_alloc.tolist())) if b > 0}
    shared_bytes = int(v_act.nbytes + (mu.nbytes if use_centering else 0) + n_active * 4)
    return {
        "name": mechanism_family,
        "packed": packed,
        "x_hat": x_hat,
        "est_ip": est_ip,
        "encode_ms": encode_ms,
        "query_ms": query_ms,
        "bytes_per_vec": budget_bytes,
        "shared_state_bytes": shared_bytes,
        "header_bytes": header_b,
        "meta": {
            "active_modes": n_active,
            "bit_histogram": bit_hist,
            "fwht_rounds": fwht_rounds,
            "beta": beta,
            "rescale": rescale_mode,
            "pre_norm": pre_norm,
            "use_centering": use_centering,
        },
    }


# ---------------------------------------------------------------------------
# Evaluation metrics & paired Wilcoxon significance
# ---------------------------------------------------------------------------


def compute_retrieval_metrics(
    x_corpus: np.ndarray,
    x_queries: np.ndarray,
    x_hat: np.ndarray,
    est_ip: np.ndarray,
    gt_ip: np.ndarray | None = None,
    gt_top10: np.ndarray | None = None,
    gt_top1: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact Recall@10, Recall@1, mean cosine fidelity, IP MSE, and per-query vectors."""
    if gt_ip is None:
        gt_ip = x_queries @ x_corpus.T
    if gt_top10 is None:
        gt_top10 = np.argpartition(-gt_ip, 10, axis=1)[:, :10]
    if gt_top1 is None:
        gt_top1 = np.argmax(gt_ip, axis=1)

    n_q = len(x_queries)
    est_top10 = np.argpartition(-est_ip, 10, axis=1)[:, :10]
    est_top1 = np.argmax(est_ip, axis=1)

    per_q_r10 = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        per_q_r10[i] = len(np.intersect1d(gt_top10[i], est_top10[i], assume_unique=True)) / 10.0
    per_q_r1 = (gt_top1 == est_top1).astype(np.float64)
    per_q_ip_mse = np.mean((gt_ip - est_ip) ** 2, axis=1).astype(np.float64)

    cn = np.linalg.norm(x_corpus, axis=1)
    hn = np.linalg.norm(x_hat, axis=1)
    per_vec_cos = (np.sum(x_corpus * x_hat, axis=1) / np.maximum(cn * hn, 1e-12)).astype(np.float64)

    r10_mean = float(np.mean(per_q_r10))
    r10_se = float(np.std(per_q_r10, ddof=1) / np.sqrt(n_q)) if n_q > 1 else 0.0
    return {
        "recall_at_10": r10_mean,
        "recall_at_10_ci95": [r10_mean - 1.96 * r10_se, r10_mean + 1.96 * r10_se],
        "recall_at_1": float(np.mean(per_q_r1)),
        "mean_cosine": float(np.mean(per_vec_cos)),
        "ip_mse": float(np.mean(per_q_ip_mse)),
        "per_query_r10": per_q_r10,
        "per_query_r1": per_q_r1,
        "per_query_ip_mse": per_q_ip_mse,
        "per_vec_cos": per_vec_cos,
    }


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 0.0, 1.0
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def paired_quant_significance(winner_raw: dict[str, Any], baseline_raw: dict[str, Any]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank tests on Recall@10, IP MSE, Recall@1, and Cosine fidelity."""
    w_r10 = winner_raw["per_query_r10"]
    b_r10 = baseline_raw["per_query_r10"]
    stat_r10, p_r10 = _safe_wilcoxon(w_r10, b_r10)

    w_mse = winner_raw["per_query_ip_mse"]
    b_mse = baseline_raw["per_query_ip_mse"]
    stat_mse, p_mse = _safe_wilcoxon(w_mse, b_mse)

    w_cos = winner_raw["per_vec_cos"]
    b_cos = baseline_raw["per_vec_cos"]
    stat_cos, p_cos = _safe_wilcoxon(w_cos, b_cos)

    w_r1 = winner_raw["per_query_r1"]
    b_r1 = baseline_raw["per_query_r1"]
    n10 = int(np.sum((w_r1 == 1) & (b_r1 == 0)))
    n01 = int(np.sum((w_r1 == 0) & (b_r1 == 1)))

    mean_w_mse = float(np.mean(w_mse))
    mean_b_mse = float(np.mean(b_mse))
    return {
        "n_queries": int(len(w_r10)),
        "recall_at_10_delta": float(np.mean(w_r10) - np.mean(b_r10)),
        "wilcoxon_stat_r10": stat_r10,
        "p_value": p_r10,
        "wilcoxon_p_r10": p_r10,
        "ip_mse_ratio_base_over_winner": float(mean_b_mse / max(mean_w_mse, 1e-15)),
        "wilcoxon_stat_ip_mse": stat_mse,
        "wilcoxon_p_ip_mse": p_mse,
        "mean_cosine_delta": float(np.mean(w_cos) - np.mean(b_cos)),
        "wilcoxon_stat_cos": stat_cos,
        "wilcoxon_p_cos": p_cos,
        "r1_fixed_n10": n10,
        "r1_broken_n01": n01,
    }


# ---------------------------------------------------------------------------
# PinForge BenchmarkMission implementation
# ---------------------------------------------------------------------------


class VectorQuantMission(BenchmarkMission):
    """PinForge Mission #2: evolve QuasiQuant codecs at exact 8x/16x/32x byte budgets."""

    def __init__(
        self,
        dataset: QuantDataset | None = None,
        ratio: int = 16,
        seed: int = 20261222,
        include_pq_baseline: bool = True,
    ) -> None:
        if ratio not in (8, 16, 32):
            raise ValueError(f"ratio must be 8, 16, or 32; got {ratio}")
        self.dataset = dataset if dataset is not None else make_synthetic_kv_dataset(seed=seed)
        self.ratio = int(ratio)
        self.seed = int(seed)
        self.budget_bytes = budget_bytes_for_ratio(self.dataset.dim, self.ratio)
        self.include_pq_baseline = include_pq_baseline

        self.name = f"vector_quant_{self.dataset.name}_{self.ratio}x"
        self.domain = "vector_kv_compression"
        self.description = (
            f"Strictly byte-matched {self.ratio}x ({self.budget_bytes} B/vec) vector and "
            f"KV-cache compression on {self.dataset.name} ({self.dataset.dim}-d float32)."
        )
        self.primary_metric = "recall_at_10"
        self.higher_is_better = True
        self.secondary_metric = "ip_mse"
        self.secondary_higher_is_better = False
        self.inspiration_query = (
            "orthogonal preconditioning non-uniform quantization rate distortion waterfilling"
        )

        # Fit train-only statistics cleanly (never sees val or test queries).
        self._pca = TrainPCABasis.fit(self.dataset.X_train)
        self._pq_codebooks = (
            fit_pq_codebooks(self.dataset.X_train, self.budget_bytes, n_iter=12, seed=self.seed)
            if include_pq_baseline
            else None
        )
        # Precompute ground-truth inner products once per split (corpus + queries fixed).
        self._gt_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for sp, q in (("val", self.dataset.X_val), ("test", self.dataset.X_test)):
            gt_ip = q @ self.dataset.X_corpus.T
            gt_t10 = np.argpartition(-gt_ip, 10, axis=1)[:, :10]
            gt_t1 = np.argmax(gt_ip, axis=1)
            self._gt_cache[sp] = (gt_ip, gt_t10, gt_t1)

    def _run_codec(self, candidate: CandidateSpec, split: str) -> dict[str, Any]:
        if split not in ("val", "test"):
            raise ValueError(f"split must be 'val' or 'test', got {split!r}")
        q = self.dataset.X_val if split == "val" else self.dataset.X_test
        fam = candidate.mechanism_family
        if fam == "sq_uniform":
            return encode_decode_score_sq_uniform(self.dataset.X_corpus, q, self.budget_bytes)
        if fam == "pca_sq8":
            return encode_decode_score_pca_sq8(
                self.dataset.X_train, self.dataset.X_corpus, q, self.budget_bytes, self._pca
            )
        if fam == "pq_kmeans":
            if self._pq_codebooks is None:
                self._pq_codebooks = fit_pq_codebooks(
                    self.dataset.X_train, self.budget_bytes, n_iter=12, seed=self.seed
                )
            return encode_decode_score_pq_kmeans(
                self.dataset.X_corpus, q, self.budget_bytes, self._pq_codebooks
            )
        if fam == "jl_proj":
            return encode_decode_score_jl_proj(
                self.dataset.X_train, self.dataset.X_corpus, q, self.budget_bytes, seed=self.seed + 99
            )
        return encode_decode_score_quasiquant(
            self.dataset.X_corpus,
            q,
            self.budget_bytes,
            mechanism_family=fam,
            params=candidate.params,
            pca=self._pca,
            seed=self.seed,
        )

    def baseline_specs(self) -> list[CandidateSpec]:
        specs = [
            CandidateSpec(candidate_id="sq_uniform", mechanism_family="sq_uniform", params={}),
            CandidateSpec(candidate_id="pca_sq8", mechanism_family="pca_sq8", params={}),
        ]
        if self.include_pq_baseline:
            specs.append(
                CandidateSpec(candidate_id="pq_kmeans", mechanism_family="pq_kmeans", params={})
            )
        specs.append(CandidateSpec(candidate_id="jl_proj", mechanism_family="jl_proj", params={}))
        return specs

    def search_space(self) -> dict[str, Any]:
        return {
            "mechanism_families": [
                "quasiquant_waterfill",
                "quasiquant_fiblock",
                "quasiquant_zero_train",
            ],
            "params": {
                "n_top_pca_modes": {"type": "int", "low": 16, "high": min(384, self.dataset.dim // 2)},
                "top_bits": {"type": "choice", "choices": [4, 6, 8, 10]},
                "fwht_rounds": {"type": "int", "low": 0, "high": 3},
                "lloyd_max_beta": {"type": "float", "low": 0.85, "high": 1.25},
                "unbiased_rescale": {"type": "choice", "choices": ["mmse", "unbiased", "norm", "none"]},
                "max_bit_width": {"type": "choice", "choices": [6, 8, 10]},
                "use_centering": {"type": "bool"},
                "pre_norm": {"type": "bool"},
            },
        }

    def evaluate(self, candidate: CandidateSpec, split: str = "val", seed: int = 0) -> EvalResult:
        del seed
        t0 = time.perf_counter()
        out = self._run_codec(candidate, split=split)
        gt_ip, gt_t10, gt_t1 = self._gt_cache[split]
        q = self.dataset.X_val if split == "val" else self.dataset.X_test
        ret = compute_retrieval_metrics(
            self.dataset.X_corpus,
            q,
            out["x_hat"],
            out["est_ip"],
            gt_ip=gt_ip,
            gt_top10=gt_t10,
            gt_top1=gt_t1,
        )
        violations: list[str] = []
        if out["bytes_per_vec"] != self.budget_bytes or out["packed"].shape[1] != self.budget_bytes:
            violations.append(
                f"byte_budget_mismatch:{out['packed'].shape[1]}!={self.budget_bytes}"
            )
        raw = {
            "per_query_r10": ret["per_query_r10"],
            "per_query_r1": ret["per_query_r1"],
            "per_query_ip_mse": ret["per_query_ip_mse"],
            "per_vec_cos": ret["per_vec_cos"],
        }
        metrics = {
            "recall_at_10": round(ret["recall_at_10"], 6),
            "recall_at_10_ci95": [round(x, 6) for x in ret["recall_at_10_ci95"]],
            "recall_at_1": round(ret["recall_at_1"], 6),
            "mean_cosine": round(ret["mean_cosine"], 6),
            "ip_mse": float(ret["ip_mse"]),
            "bytes_per_vec": int(out["bytes_per_vec"]),
            "raw_bytes_per_vec": int(self.dataset.dim * 4),
            "compression_ratio": float((self.dataset.dim * 4) / out["bytes_per_vec"]),
            "header_bytes": int(out["header_bytes"]),
            "shared_state_bytes": int(out["shared_state_bytes"]),
            "encode_ms": round(float(out["encode_ms"]), 3),
            "query_ms": round(float(out["query_ms"]), 3),
            "codec_meta": out["meta"],
        }
        return EvalResult(
            candidate_id=candidate.candidate_id,
            split=split,
            seed=self.seed,
            primary=float(ret["recall_at_10"]),
            secondary=float(ret["ip_mse"]),
            feasible=(len(violations) == 0),
            constraint_violations=violations,
            metrics=metrics,
            raw_outcomes=raw,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def pair_significance(self, winner_raw: Any, baseline_raw: Any) -> dict[str, Any]:
        return paired_quant_significance(winner_raw, baseline_raw)


# ---------------------------------------------------------------------------
# Fast live comparison entry point for Web Studio
# ---------------------------------------------------------------------------


def run_live_quant_comparison(
    ratio: int = 16,
    n_vectors: int = 2000,
    seed: int = 20261222,
    dim: int = 256,
) -> dict[str, Any]:
    """Fast self-contained comparison for the live PinForge Web Studio (< 2s)."""
    if ratio not in (8, 16, 32):
        raise ValueError(f"ratio must be 8, 16, or 32; got {ratio}")
    n_corpus = max(200, int(n_vectors))
    n_train = min(1200, max(400, n_corpus // 2))
    n_test = min(250, max(100, n_corpus // 8))
    ds = make_synthetic_kv_dataset(
        seed=seed,
        n_train=n_train,
        n_val=100,
        n_test=n_test,
        n_corpus=n_corpus,
        dim=dim,
        n_clusters=48,
        zipf_alpha=0.40,
        n_outliers=max(8, dim // 42),
    )
    mission = VectorQuantMission(dataset=ds, ratio=ratio, seed=seed, include_pq_baseline=True)
    specs = [
        *mission.baseline_specs(),
        CandidateSpec(
            candidate_id="pinforge_zero_train",
            mechanism_family="quasiquant_zero_train",
            params={"fwht_rounds": 2, "lloyd_max_beta": 1.0, "unbiased_rescale": "mmse"},
        ),
        CandidateSpec(
            candidate_id="pinforge_quasiquant",
            mechanism_family="quasiquant_waterfill",
            params={
                "fwht_rounds": 2,
                "lloyd_max_beta": 1.05,
                "unbiased_rescale": "mmse",
                "max_bit_width": 10,
                "use_centering": True,
                "pre_norm": True,
            },
        ),
    ]
    evals = {sp.candidate_id: mission.evaluate(sp, split="test", seed=seed) for sp in specs}
    winner_ev = evals["pinforge_quasiquant"]
    rows: list[dict[str, Any]] = []
    for sp in specs:
        ev = evals[sp.candidate_id]
        row = {
            "method": sp.candidate_id,
            "mechanism_family": sp.mechanism_family,
            "recall_at_10": ev.metrics["recall_at_10"],
            "recall_at_1": ev.metrics["recall_at_1"],
            "mean_cosine": ev.metrics["mean_cosine"],
            "ip_mse": ev.metrics["ip_mse"],
            "bytes_per_vec": ev.metrics["bytes_per_vec"],
            "shared_state_bytes": ev.metrics["shared_state_bytes"],
            "encode_ms": ev.metrics["encode_ms"],
            "query_ms": ev.metrics["query_ms"],
            "feasible": ev.feasible,
        }
        if sp.candidate_id != "pinforge_quasiquant":
            sig = mission.pair_significance(winner_ev.raw_outcomes, ev.raw_outcomes)
            row["wilcoxon_p_r10_vs_winner"] = sig["wilcoxon_p_r10"]
            row["wilcoxon_p_ip_mse_vs_winner"] = sig["wilcoxon_p_ip_mse"]
            row["r10_gain_pts"] = round(sig["recall_at_10_delta"] * 100.0, 3)
            row["ip_mse_reduction_x"] = round(sig["ip_mse_ratio_base_over_winner"], 3)
        rows.append(row)

    return {
        "mission": "vector_quant",
        "dataset": ds.name,
        "dim": ds.dim,
        "ratio": ratio,
        "budget_bytes": mission.budget_bytes,
        "raw_bytes_per_vec": ds.dim * 4,
        "n_corpus": n_corpus,
        "n_queries": n_test,
        "seed": seed,
        "results": rows,
    }


__all__ = [
    "FWHTPlan",
    "QuantDataset",
    "TrainPCABasis",
    "VectorQuantMission",
    "budget_bytes_for_ratio",
    "compute_retrieval_metrics",
    "default_antigravity_db_path",
    "encode_decode_score_jl_proj",
    "encode_decode_score_pca_sq8",
    "encode_decode_score_pq_kmeans",
    "encode_decode_score_quasiquant",
    "encode_decode_score_sq_uniform",
    "fit_pq_codebooks",
    "lloyd_max_gaussian",
    "load_antigravity_dataset",
    "make_synthetic_kv_dataset",
    "paired_quant_significance",
    "run_live_quant_comparison",
]
