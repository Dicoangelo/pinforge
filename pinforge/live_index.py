"""Live 16x / 32x compressed semantic search index powered by PinForge-QuasiQuant.

Compresses active 384-d all-MiniLM-L6-v2 embeddings from ~/.agent-core/storage/antigravity_vec.db
into strictly byte-packed uint8 codes (96 B/vec at 16x, 48 B/vec at 32x) with:
- Exact SHA-256[:16] token exclusion filter (zero employer/work/private records retained)
- Credential and email scrubbing on stored display snippets
- Pure NumPy transform-space asymmetric inner-product scoring directly from packed uint8 bytes
- Local offline query embedding via cached sentence-transformers/all-MiniLM-L6-v2
- Self-contained .pfidx archive saved under ~/.local/share/pinforge/ with 0o600 permissions

Raw finding texts live strictly inside the local .pfidx file and are never emitted in stats().
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pinforge.missions.vector_quant import (
    FWHTPlan,
    TrainPCABasis,
    _allocate_waterfill_bits,
    _quantize_thresholds,
    budget_bytes_for_ratio,
    default_antigravity_db_path,
    lloyd_max_gaussian,
)

# Verified SHA-256[:16] exclusion hashes (matches fiblock.py without storing plaintext tokens).
_EXCLUDED_TOKEN_SHA256_16 = frozenset({
    "0d917a8164be833e",
    "0d9c9c9a65f0393d",
    "2d5efaf5367f80f2",
    "30605408377b017a",
    "5a800c31a9b9b26e",
    "8a500cba7ae58c3c",
    "a095e55080d9294e",
    "b5738c169b693bee",
    "b6f2920002873556",
    "cb37790a8586667f",
    "d7ebc9cfd9f1b9f4",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_SECRET_RES = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)

_MAGIC_FORMAT = "pinforge.pfidx.v1"
_ACTIVE_DIM = 384
_PADDED_DIM = 1024
_DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

try:
    import numba as _numba  # type: ignore[import-not-found]

    @_numba.njit(parallel=True, fastmath=True, cache=False)
    def _numba_lut_scan(
        pay_t: np.ndarray, luts: np.ndarray, scales: np.ndarray, q_mu: np.float32
    ) -> np.ndarray:
        nb, n = pay_t.shape
        out = np.empty(n, dtype=np.float32)
        for i in _numba.prange(n):
            acc = np.float32(0.0)
            for j in range(nb):
                acc += luts[j, pay_t[j, i]]
            out[i] = acc * scales[i] + q_mu
        return out

    _NUMBA_AVAILABLE = True
except Exception:
    _numba_lut_scan = None
    _NUMBA_AVAILABLE = False


def default_index_path(ratio: int = 16) -> Path:
    """Return home-relative default path for the local compressed index file."""
    return Path.home() / ".local" / "share" / "pinforge" / f"antigravity_{ratio}x.pfidx"


def _token_is_excluded(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    for tok in _TOKEN_RE.findall(lowered):
        if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
    for htok in _HYPHEN_TOKEN_RE.findall(lowered):
        if hashlib.sha256(htok.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
        joined = htok.replace("-", "")
        if hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
    return False


def _scrub_snippet(text: str, max_chars: int = 320) -> str:
    clean = " ".join((text or "").split())
    for pat in _SECRET_RES:
        clean = pat.sub("[REDACTED]", clean)
    if len(clean) > max_chars:
        return clean[: max_chars - 3].rstrip() + "..."
    return clean


def _pack_tier_bytes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes in [0, 2^bits - 1] into byte-aligned uint8 columns for fast decoding."""
    n, m = codes.shape
    if m == 0:
        return np.empty((n, 0), dtype=np.uint8)
    if bits == 8:
        return codes.astype(np.uint8, copy=False)
    if bits == 4:
        if m % 2 != 0:
            raise ValueError(f"4-bit tier width must be even, got {m}")
        c = codes.astype(np.uint8, copy=False)
        return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8, copy=False)
    if bits == 2:
        if m % 4 != 0:
            raise ValueError(f"2-bit tier width must be divisible by 4, got {m}")
        c = codes.astype(np.uint8, copy=False)
        return (
            c[:, 0::4]
            | (c[:, 1::4] << 2)
            | (c[:, 2::4] << 4)
            | (c[:, 3::4] << 6)
        ).astype(np.uint8, copy=False)
    if bits == 1:
        if m % 8 != 0:
            raise ValueError(f"1-bit tier width must be divisible by 8, got {m}")
        return np.packbits(codes.astype(np.uint8, copy=False), axis=1, bitorder="little")
    raise ValueError(f"Fast byte-aligned packer expects bits in (1, 2, 4, 8), got {bits}")


def _unpack_tier_bytes(packed_slice: np.ndarray, bits: int) -> np.ndarray:
    """Fast vectorized unpacker returning (N, m) uint8 codes without np.unpackbits overhead."""
    n, nb = packed_slice.shape
    if nb == 0:
        return np.empty((n, 0), dtype=np.uint8)
    if bits == 8:
        return packed_slice
    if bits == 4:
        out = np.empty((n, nb * 2), dtype=np.uint8)
        out[:, 0::2] = packed_slice & 0x0F
        out[:, 1::2] = packed_slice >> 4
        return out
    if bits == 2:
        out = np.empty((n, nb * 4), dtype=np.uint8)
        out[:, 0::4] = packed_slice & 0x03
        out[:, 1::4] = (packed_slice >> 2) & 0x03
        out[:, 2::4] = (packed_slice >> 4) & 0x03
        out[:, 3::4] = packed_slice >> 6
        return out
    if bits == 1:
        return np.unpackbits(packed_slice, axis=1, bitorder="little")
    raise ValueError(f"Fast byte-aligned unpacker expects bits in (1, 2, 4, 8), got {bits}")


def _allocate_byte_aligned_tiers(eigvar: np.ndarray, payload_bytes: int) -> list[tuple[int, int]]:
    """Allocate waterfilled (bits, n_modes) tiers strictly using (1, 2, 4, 8)-bit byte-aligned chunks.

    Guarantees exact byte sum == payload_bytes and total modes <= len(eigvar).
    """
    total_bits = payload_bytes * 8
    raw_alloc = _allocate_waterfill_bits(eigvar, total_bits=total_bits, max_bit_width=8)
    d = len(eigvar)
    counts: dict[int, int] = {8: 0, 4: 0, 2: 0, 1: 0}
    # Round strictly DOWN to power-of-2 bit widths so initial byte usage never exceeds payload_bytes.
    for b in raw_alloc.tolist():
        if b >= 8:
            counts[8] += 1
        elif b >= 4:
            counts[4] += 1
        elif b >= 2:
            counts[2] += 1
        elif b >= 1:
            counts[1] += 1

    byte_map = {b: counts[b] // (8 // b) for b in (8, 4, 2, 1)}
    used_bytes = sum(byte_map.values())
    active_limit = min(d, int(np.sum(eigvar > 1e-12)))

    def _total_modes() -> int:
        return sum(byte_map[b] * (8 // b) for b in (8, 4, 2, 1))

    # Spend leftover bytes using marginal rate-distortion gain (add modes or upgrade tier).
    while used_bytes < payload_bytes:
        m = _total_modes()
        if m + 4 <= active_limit and eigvar[m] > 1e-6:
            byte_map[2] += 1
            used_bytes += 1
        elif m + 2 <= active_limit:
            byte_map[4] += 1
            used_bytes += 1
        elif m + 8 <= active_limit:
            byte_map[1] += 1
            used_bytes += 1
        elif m < active_limit:
            byte_map[8] += 1
            used_bytes += 1
        elif byte_map[4] > 0:
            byte_map[4] -= 1
            byte_map[8] += 2
            used_bytes += 1
        elif byte_map[2] > 0:
            byte_map[2] -= 1
            byte_map[4] += 2
            used_bytes += 1
        elif byte_map[1] > 0:
            byte_map[1] -= 1
            byte_map[2] += 2
            used_bytes += 1
        else:
            break

    # Guarantee total_modes <= d while keeping exact byte count constant.
    while _total_modes() > d:
        if byte_map[1] > 0:
            byte_map[1] -= 1
            byte_map[2] += 1
        elif byte_map[2] > 0:
            byte_map[2] -= 1
            byte_map[4] += 1
        elif byte_map[4] > 0:
            byte_map[4] -= 1
            byte_map[8] += 1
        else:
            break

    aligned = [(b, byte_map[b] * (8 // b)) for b in (8, 4, 2, 1) if byte_map[b] > 0]
    if sum((cnt * b) // 8 for b, cnt in aligned) != payload_bytes:
        raise ValueError(f"Failed to match exact payload budget {payload_bytes} B: {aligned}")
    return aligned


@dataclass
class _TierRuntime:
    bits: int
    mode_start: int
    mode_end: int
    byte_start: int
    byte_end: int
    s_tier: float
    centroids: np.ndarray
    thresholds: np.ndarray
    plan: FWHTPlan | None
    c_lut_t: np.ndarray


class CompressedVectorIndex:
    """Reusable byte-packed PinForge-QuasiQuant live semantic search index."""

    def __init__(
        self,
        *,
        dim: int,
        ratio: int,
        budget_bytes: int,
        packed_codes: np.ndarray,
        mu: np.ndarray,
        v_act: np.ndarray,
        tiers: list[tuple[int, int, float]],
        fwht_rounds: int,
        beta: float,
        seed: int,
        records: list[dict[str, Any]],
        build_stats: dict[str, Any],
        embed_model_name: str = _DEFAULT_EMBED_MODEL,
    ) -> None:
        self.dim = int(dim)
        self.ratio = int(ratio)
        self.budget_bytes = int(budget_bytes)
        self.packed_codes = np.ascontiguousarray(packed_codes, dtype=np.uint8)
        self.mu = np.ascontiguousarray(mu, dtype=np.float32)
        self.v_act = np.ascontiguousarray(v_act, dtype=np.float32)
        self.tier_defs = list(tiers)
        self.fwht_rounds = int(fwht_rounds)
        self.beta = float(beta)
        self.seed = int(seed)
        self.records = records
        self.build_stats = dict(build_stats)
        self.embed_model_name = embed_model_name
        self._embedder: Any = None
        self._scales_f32 = np.ascontiguousarray(
            self.packed_codes[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
        )
        self._payload_u8 = self.packed_codes[:, 2:]
        # Transposed contiguous (payload_bytes, N) view keeps identical byte count while
        # making LUT256 scans sequential across corpus vectors in L2/L3 cache.
        self._payload_t = np.ascontiguousarray(self._payload_u8.T)
        self._luts_buf = np.zeros((self._payload_t.shape[0], 256), dtype=np.float32)
        self._scoring_backend = "numba_lut256" if _NUMBA_AVAILABLE else "numpy_lut256"
        self._runtimes = self._build_runtimes()
        if _NUMBA_AVAILABLE and _numba_lut_scan is not None and len(self.packed_codes) > 0:
            _ = _numba_lut_scan(self._payload_t, self._luts_buf, self._scales_f32, np.float32(0.0))

    def _build_runtimes(self) -> list[_TierRuntime]:
        rts: list[_TierRuntime] = []
        bvals = np.arange(256, dtype=np.uint8)
        m_off = 0
        b_off = 0
        for b, count, s_tier in self.tier_defs:
            nb = (count * b) // 8
            c_b, t_b, _ = lloyd_max_gaussian(b)
            cents = (c_b * np.float32(s_tier)).astype(np.float32)
            k_per_byte = 8 // b
            mask = (1 << b) - 1
            codes_lut = np.stack([(bvals >> (j * b)) & mask for j in range(k_per_byte)], axis=1)
            c_lut_t = np.ascontiguousarray(cents[codes_lut].T, dtype=np.float32)
            plan = (
                FWHTPlan.build(count, self.fwht_rounds, seed=self.seed + 1000 + b * 31)
                if (self.fwht_rounds > 0 and count >= 8)
                else None
            )
            rts.append(
                _TierRuntime(
                    bits=b,
                    mode_start=m_off,
                    mode_end=m_off + count,
                    byte_start=b_off,
                    byte_end=b_off + nb,
                    s_tier=float(s_tier),
                    centroids=cents,
                    thresholds=t_b.astype(np.float32),
                    plan=plan,
                    c_lut_t=c_lut_t,
                )
            )
            m_off += count
            b_off += nb
        return rts

    @staticmethod
    def _encode_vectors(
        x_all: np.ndarray,
        mu: np.ndarray,
        v_act: np.ndarray,
        runtimes: list[_TierRuntime],
        payload_bytes: int,
    ) -> np.ndarray:
        n = len(x_all)
        budget = payload_bytes + 2
        xc = x_all - mu
        true_norms = np.linalg.norm(xc, axis=1).astype(np.float32)
        y_act = xc @ v_act.T
        u_act = y_act / np.maximum(true_norms[:, None], 1e-8)

        packed = np.zeros((n, budget), dtype=np.uint8)
        dot_acc = np.zeros(n, dtype=np.float32)
        hn2_acc = np.zeros(n, dtype=np.float32)
        for rt in runtimes:
            ub = u_act[:, rt.mode_start : rt.mode_end]
            s_t = np.float32(max(rt.s_tier, 1e-8))
            if rt.plan is not None:
                zb = rt.plan.forward(ub)
                codes = _quantize_thresholds(zb / s_t, rt.thresholds, rt.bits).astype(np.uint8)
                z_hat = rt.centroids[codes]
                dot_acc += np.sum(zb * z_hat, axis=1)
                hn2_acc += np.sum(z_hat * z_hat, axis=1)
            else:
                codes = _quantize_thresholds(ub / s_t, rt.thresholds, rt.bits).astype(np.uint8)
                z_hat = rt.centroids[codes]
                dot_acc += np.sum(ub * z_hat, axis=1)
                hn2_acc += np.sum(z_hat * z_hat, axis=1)
            packed[:, 2 + rt.byte_start : 2 + rt.byte_end] = _pack_tier_bytes(codes, rt.bits)

        dot_y = dot_acc * true_norms
        scale_h = np.clip(dot_y / np.maximum(hn2_acc, 1e-10), 0.0, 64.0).astype(np.float16)
        packed[:, :2] = scale_h.view(np.uint8).reshape(n, 2)
        return packed

    @staticmethod
    def _fit_model(
        x_train: np.ndarray,
        budget_bytes: int,
        fwht_rounds: int,
        beta: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, float]], list[_TierRuntime]]:
        pca = TrainPCABasis.fit(x_train)
        payload_bytes = budget_bytes - 2
        tier_pairs = _allocate_byte_aligned_tiers(pca.unit_eigvar, payload_bytes=payload_bytes)
        n_active = sum(cnt for _, cnt in tier_pairs)
        v_act = np.ascontiguousarray(pca.vt[:n_active], dtype=np.float32)

        tier_defs: list[tuple[int, int, float]] = []
        m_off = 0
        for b, cnt in tier_pairs:
            ev_slice = pca.unit_eigvar[m_off : m_off + cnt]
            s_tier = float(np.sqrt(max(float(np.mean(ev_slice)), 1e-12))) * float(beta)
            tier_defs.append((b, cnt, s_tier))
            m_off += cnt

        dummy = np.zeros((1, budget_bytes), dtype=np.uint8)
        tmp = CompressedVectorIndex(
            dim=x_train.shape[1],
            ratio=max(1, (x_train.shape[1] * 4) // budget_bytes),
            budget_bytes=budget_bytes,
            packed_codes=dummy,
            mu=pca.mean,
            v_act=v_act,
            tiers=tier_defs,
            fwht_rounds=fwht_rounds,
            beta=beta,
            seed=seed,
            records=[],
            build_stats={},
        )
        return pca.mean, v_act, tier_defs, tmp._runtimes

    @classmethod
    def _load_clean_antigravity_rows(
        cls,
        db_path: Path,
        *,
        snippet_chars: int = 320,
    ) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        if not db_path.is_file():
            raise FileNotFoundError(f"Database not found: {db_path}")

        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            meta_info = dict(con.execute("SELECT key, value FROM vec_index_meta").fetchall())
            chunk_rows = con.execute(
                """
                SELECT c.chunk_id, c.validity, v.vectors
                FROM vec_findings_chunks c
                JOIN vec_findings_vector_chunks00 v ON c.chunk_id = v.rowid
                ORDER BY c.chunk_id
                """
            ).fetchall()
            chunk_arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for chunk_id, validity, blob in chunk_rows:
                arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, _PADDED_DIM)
                mask = np.unpackbits(np.frombuffer(validity, dtype=np.uint8), bitorder="little")[
                    : len(arr)
                ].astype(bool)
                chunk_arrays[int(chunk_id)] = (arr, mask)

            joined = con.execute(
                """
                SELECT vr.rowid, vr.chunk_id, vr.chunk_offset,
                       vm.entity_id, vm.content, vm.metadata, vm.created_at
                FROM vec_findings_rowids vr
                JOIN vector_metadata vm ON vm.rowid = vr.rowid
                ORDER BY vr.rowid
                """
            ).fetchall()
        finally:
            con.close()

        n_total = len(joined)
        n_excluded = 0
        kept_vecs: list[np.ndarray] = []
        records: list[dict[str, Any]] = []
        for _rowid, chunk_id, chunk_offset, entity_id, content, meta_json, created_at in joined:
            arr, mask = chunk_arrays[int(chunk_id)]
            off = int(chunk_offset)
            if off >= len(arr) or not mask[off]:
                continue
            eid_s = str(entity_id or "")
            cnt_s = str(content or "")
            meta_s = str(meta_json or "")
            if _token_is_excluded(cnt_s) or _token_is_excluded(eid_s) or _token_is_excluded(meta_s):
                n_excluded += 1
                continue
            proj = ""
            if meta_s:
                try:
                    mobj = json.loads(meta_s)
                    if isinstance(mobj, dict):
                        proj = _scrub_snippet(str(mobj.get("project", "")), max_chars=80)
                except ValueError:
                    proj = ""
            kept_vecs.append(arr[off, :_ACTIVE_DIM])
            records.append(
                {
                    "entity_id": eid_s,
                    "project": proj,
                    "created_at": str(created_at or ""),
                    "snippet": _scrub_snippet(cnt_s, max_chars=snippet_chars),
                }
            )

        if not kept_vecs:
            raise RuntimeError("No clean vectors remained after exclusion filtering")
        x_clean = np.asarray(kept_vecs, dtype=np.float32)
        load_meta = {
            "source_total_vectors": int(n_total),
            "excluded_filtered_count": int(n_excluded),
            "clean_vectors": int(len(x_clean)),
            "source_embedding_meta": meta_info,
            "active_dim": _ACTIVE_DIM,
            "padded_source_dim": _PADDED_DIM,
        }
        return x_clean, records, load_meta

    @classmethod
    def build_from_antigravity_db(
        cls,
        db_path: Path | None = None,
        *,
        ratio: int = 16,
        seed: int = 20261222,
        n_train_pca: int = 6000,
        n_eval_queries: int = 500,
        fwht_rounds: int = 2,
        beta: float = 1.05,
        snippet_chars: int = 320,
    ) -> CompressedVectorIndex:
        """Build a live compressed index from antigravity_vec.db with held-out recall verification."""
        if ratio not in (8, 16, 32):
            raise ValueError(f"ratio must be 8, 16, or 32; got {ratio}")
        path = Path(db_path) if db_path is not None else default_antigravity_db_path()
        t_start = time.perf_counter()
        x_all, records, load_meta = cls._load_clean_antigravity_rows(path, snippet_chars=snippet_chars)
        n_clean = len(x_all)
        budget_bytes = budget_bytes_for_ratio(_ACTIVE_DIM, ratio)

        # Strictly disjoint held-out evaluation split for honest recall & latency stats.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_clean)
        n_eval = min(int(n_eval_queries), max(50, n_clean // 10))
        n_tr = min(int(n_train_pca), n_clean - n_eval)
        eval_idx = perm[:n_eval]
        train_idx = perm[n_eval : n_eval + n_tr]
        corpus_idx = perm[n_eval:]

        mu_ev, v_ev, tiers_ev, rts_ev = cls._fit_model(
            x_all[train_idx], budget_bytes=budget_bytes, fwht_rounds=fwht_rounds, beta=beta, seed=seed
        )
        packed_ev = cls._encode_vectors(
            x_all[corpus_idx], mu_ev, v_ev, rts_ev, payload_bytes=budget_bytes - 2
        )
        eval_index = cls(
            dim=_ACTIVE_DIM,
            ratio=ratio,
            budget_bytes=budget_bytes,
            packed_codes=packed_ev,
            mu=mu_ev,
            v_act=v_ev,
            tiers=tiers_ev,
            fwht_rounds=fwht_rounds,
            beta=beta,
            seed=seed,
            records=[],
            build_stats={},
        )

        # Measure exact Recall@10, Recall@1, IP MSE, and single-query latency vs brute-force FP32.
        x_corpus_ev = x_all[corpus_idx]
        x_q_ev = x_all[eval_idx]
        r10_list: list[float] = []
        r1_list: list[float] = []
        mse_list: list[float] = []
        q_ms_list: list[float] = []
        fp32_ms_list: list[float] = []
        # Warm up once outside timed loop.
        _ = eval_index.score_vector(x_q_ev[0])
        for qi in range(n_eval):
            qv = x_q_ev[qi]
            tf0 = time.perf_counter()
            gt_ip = x_corpus_ev @ qv
            fp32_ms_list.append((time.perf_counter() - tf0) * 1000.0)
            gt_t10 = np.argpartition(-gt_ip, 10)[:10]
            gt_t1 = int(np.argmax(gt_ip))

            tq0 = time.perf_counter()
            est_ip = eval_index.score_vector(qv)
            q_ms_list.append((time.perf_counter() - tq0) * 1000.0)
            est_t10 = np.argpartition(-est_ip, 10)[:10]
            est_t1 = int(np.argmax(est_ip))

            r10_list.append(len(np.intersect1d(gt_t10, est_t10, assume_unique=True)) / 10.0)
            r1_list.append(1.0 if gt_t1 == est_t1 else 0.0)
            mse_list.append(float(np.mean((gt_ip - est_ip) ** 2)))

        # Build the full deployed index across all clean vectors.
        t_enc0 = time.perf_counter()
        full_train_idx = perm[: min(int(n_train_pca), n_clean)]
        mu, v_act, tier_defs, rts = cls._fit_model(
            x_all[full_train_idx], budget_bytes=budget_bytes, fwht_rounds=fwht_rounds, beta=beta, seed=seed
        )
        packed_full = cls._encode_vectors(x_all, mu, v_act, rts, payload_bytes=budget_bytes - 2)
        build_encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        # Measure reconstruction cosine on a 2,000-vector sample for honest fidelity reporting.
        sample_idx = perm[: min(2000, n_clean)]
        cos_sample = eval_cosine_sample(
            x_all[sample_idx], packed_full[sample_idx], mu, v_act, rts
        )

        # Measure single-query latency on the full index as well.
        full_tmp = cls(
            dim=_ACTIVE_DIM,
            ratio=ratio,
            budget_bytes=budget_bytes,
            packed_codes=packed_full,
            mu=mu,
            v_act=v_act,
            tiers=tier_defs,
            fwht_rounds=fwht_rounds,
            beta=beta,
            seed=seed,
            records=[],
            build_stats={},
        )
        _ = full_tmp.score_vector(x_all[eval_idx[0]])
        full_q_ms: list[float] = []
        for qi in range(min(200, n_eval)):
            t0 = time.perf_counter()
            _ = full_tmp.score_vector(x_all[eval_idx[qi]])
            full_q_ms.append((time.perf_counter() - t0) * 1000.0)

        raw_active_bytes = int(n_clean * _ACTIVE_DIM * 4)
        raw_padded_bytes = int(n_clean * _PADDED_DIM * 4)
        packed_bytes = int(packed_full.nbytes)
        shared_model_bytes = int(mu.nbytes + v_act.astype(np.float16).nbytes + len(tier_defs) * 12)
        q_arr = np.asarray(full_q_ms, dtype=np.float64)
        build_stats: dict[str, Any] = {
            **load_meta,
            "ratio_nominal": int(ratio),
            "bytes_per_vec": int(budget_bytes),
            "raw_active_mb": round(raw_active_bytes / (1024 * 1024), 4),
            "raw_padded_mb": round(raw_padded_bytes / (1024 * 1024), 4),
            "packed_vectors_mb": round(packed_bytes / (1024 * 1024), 4),
            "shared_model_kb": round(shared_model_bytes / 1024.0, 2),
            "compression_ratio_vs_active_fp32": round(raw_active_bytes / packed_bytes, 4),
            "compression_ratio_vs_active_with_model": round(
                raw_active_bytes / (packed_bytes + shared_model_bytes), 4
            ),
            "compression_ratio_vs_padded_fp32": round(raw_padded_bytes / packed_bytes, 4),
            "tier_layout": [{"bits": b, "modes": cnt, "s_tier": round(s, 6)} for b, cnt, s in tier_defs],
            "fwht_rounds": int(fwht_rounds),
            "beta": float(beta),
            "n_eval_queries_held_out": int(n_eval),
            "recall_at_10_vs_fp32": round(float(np.mean(r10_list)), 6),
            "recall_at_1_vs_fp32": round(float(np.mean(r1_list)), 6),
            "ip_mse_vs_fp32": float(np.mean(mse_list)),
            "mean_cosine_sample_2k": round(float(cos_sample), 6),
            "mean_query_ms": round(float(np.mean(q_arr)), 3),
            "p50_query_ms": round(float(np.percentile(q_arr, 50)), 3),
            "p95_query_ms": round(float(np.percentile(q_arr, 95)), 3),
            "mean_fp32_query_ms": round(float(np.mean(fp32_ms_list)), 3),
            "scoring_backend": full_tmp._scoring_backend,
            "build_encode_ms": round(build_encode_ms, 2),
            "total_build_s": round(time.perf_counter() - t_start, 3),
            "seed": int(seed),
            "filter_hash_count": len(_EXCLUDED_TOKEN_SHA256_16),
        }
        return cls(
            dim=_ACTIVE_DIM,
            ratio=ratio,
            budget_bytes=budget_bytes,
            packed_codes=packed_full,
            mu=mu,
            v_act=v_act,
            tiers=tier_defs,
            fwht_rounds=fwht_rounds,
            beta=beta,
            seed=seed,
            records=records,
            build_stats=build_stats,
        )

    def score_vector(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute asymmetric transform-space inner products directly from packed uint8 bytes."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, self.dim)
        q_act = q @ self.v_act.T
        q_mu = np.float32((q @ self.mu)[0])
        luts = self._luts_buf
        for rt in self._runtimes:
            q_sub = q_act[:, rt.mode_start : rt.mode_end]
            q_t = rt.plan.forward(q_sub)[0] if rt.plan is not None else q_sub[0]
            nb = rt.byte_end - rt.byte_start
            k_per_byte = 8 // rt.bits
            luts[rt.byte_start : rt.byte_end] = q_t.reshape(nb, k_per_byte) @ rt.c_lut_t
        if _NUMBA_AVAILABLE and _numba_lut_scan is not None:
            return _numba_lut_scan(self._payload_t, luts, self._scales_f32, q_mu)
        n = len(self.packed_codes)
        acc = np.zeros(n, dtype=np.float32)
        pay_t = self._payload_t
        for j in range(pay_t.shape[0]):
            acc += luts[j, pay_t[j]]
        return acc * self._scales_f32 + q_mu

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.embed_model_name, local_files_only=True, device="cpu"
            )
        return self._embedder

    def embed_query(self, query_text: str) -> np.ndarray:
        """Embed a user query offline via cached all-MiniLM-L6-v2."""
        emb = self._get_embedder().encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        return np.asarray(emb, dtype=np.float32)

    def search_vector(self, query_vec: np.ndarray, top_k: int = 10) -> tuple[list[dict[str, Any]], float]:
        """Return top-k matches for a 384-d query vector plus pure scoring latency in ms."""
        t0 = time.perf_counter()
        scores = self.score_vector(query_vec)
        k = max(1, min(int(top_k), len(scores)))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        ms = (time.perf_counter() - t0) * 1000.0
        hits: list[dict[str, Any]] = []
        for rank, idx_raw in enumerate(top_idx.tolist(), start=1):
            rec = self.records[idx_raw] if idx_raw < len(self.records) else {}
            hits.append(
                {
                    "rank": rank,
                    "score": round(float(scores[idx_raw]), 5),
                    "entity_id": rec.get("entity_id", ""),
                    "project": rec.get("project", ""),
                    "created_at": rec.get("created_at", ""),
                    "snippet": rec.get("snippet", ""),
                }
            )
        return hits, ms

    def search(self, query_text: str, top_k: int = 10) -> dict[str, Any]:
        """Embed query locally and execute live compressed search."""
        te0 = time.perf_counter()
        qvec = self.embed_query(query_text)
        embed_ms = (time.perf_counter() - te0) * 1000.0
        hits, search_ms = self.search_vector(qvec, top_k=top_k)
        return {
            "query": query_text,
            "top_k": len(hits),
            "index_search_ms": round(search_ms, 3),
            "embed_ms": round(embed_ms, 3),
            "total_ms": round(embed_ms + search_ms, 3),
            "hits": hits,
        }

    def save(self, path: Path | None = None) -> Path:
        """Persist self-contained .pfidx archive with 0o600 local permissions."""
        out_path = Path(path) if path is not None else default_index_path(self.ratio)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        codes_bytes = self.packed_codes.tobytes()
        codes_sha = hashlib.sha256(codes_bytes).hexdigest()

        model_buf = io.BytesIO()
        np.savez(
            model_buf,
            mu=self.mu.astype(np.float32),
            v_act=self.v_act.astype(np.float16),
        )
        model_bytes = model_buf.getvalue()
        records_lines = "\n".join(json.dumps(r, ensure_ascii=True) for r in self.records).encode("utf-8")

        manifest = {
            "format": _MAGIC_FORMAT,
            "dim": self.dim,
            "ratio": self.ratio,
            "budget_bytes": self.budget_bytes,
            "n_vectors": int(len(self.packed_codes)),
            "codes_sha256": codes_sha,
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "tiers": [[int(b), int(c), float(s)] for b, c, s in self.tier_defs],
            "fwht_rounds": self.fwht_rounds,
            "beta": self.beta,
            "seed": self.seed,
            "embed_model_name": self.embed_model_name,
            "build_stats": self.build_stats,
        }

        fd, tmp_name = tempfile.mkstemp(prefix=".pfidx_", suffix=".tmp", dir=str(out_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_path, mode="w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest, indent=2), compress_type=zipfile.ZIP_STORED)
                zf.writestr("codes.u8", codes_bytes, compress_type=zipfile.ZIP_STORED)
                zf.writestr("model.npz", model_bytes, compress_type=zipfile.ZIP_STORED)
                zf.writestr("records.jsonl", records_lines, compress_type=zipfile.ZIP_DEFLATED)
            os.chmod(tmp_path, 0o600)
            tmp_path.replace(out_path)
            os.chmod(out_path, 0o600)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        self.build_stats["index_file_mb"] = round(out_path.stat().st_size / (1024 * 1024), 4)
        self.build_stats["index_file_bytes"] = int(out_path.stat().st_size)
        with zipfile.ZipFile(out_path, mode="r") as zf:
            text_info = zf.getinfo("records.jsonl")
            self.build_stats["text_store_compressed_mb"] = round(
                text_info.compress_size / (1024 * 1024), 4
            )
        return out_path

    @classmethod
    def load(cls, path: Path | None = None, *, ratio: int = 16) -> CompressedVectorIndex:
        """Load and SHA-256-verify a saved .pfidx compressed index."""
        in_path = Path(path) if path is not None else default_index_path(ratio)
        with zipfile.ZipFile(in_path, mode="r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            if manifest.get("format") != _MAGIC_FORMAT:
                raise ValueError(f"Unsupported .pfidx format: {manifest.get('format')!r}")
            codes_bytes = zf.read("codes.u8")
            if hashlib.sha256(codes_bytes).hexdigest() != manifest["codes_sha256"]:
                raise ValueError("Corrupted .pfidx archive: codes.u8 SHA-256 mismatch")
            model_bytes = zf.read("model.npz")
            if hashlib.sha256(model_bytes).hexdigest() != manifest["model_sha256"]:
                raise ValueError("Corrupted .pfidx archive: model.npz SHA-256 mismatch")
            rec_info = zf.getinfo("records.jsonl")
            text_store_mb = round(rec_info.compress_size / (1024 * 1024), 4)
            rec_raw = zf.read("records.jsonl").decode("utf-8")

        n_vec = int(manifest["n_vectors"])
        budget = int(manifest["budget_bytes"])
        packed = np.frombuffer(codes_bytes, dtype=np.uint8).reshape(n_vec, budget).copy()
        with np.load(io.BytesIO(model_bytes)) as data:
            mu = data["mu"].astype(np.float32)
            v_act = data["v_act"].astype(np.float32)
        records = [json.loads(line) for line in rec_raw.splitlines() if line.strip()]
        tiers = [(int(b), int(c), float(s)) for b, c, s in manifest["tiers"]]
        stats = dict(manifest.get("build_stats", {}))
        stats["index_file_bytes"] = int(in_path.stat().st_size)
        stats["index_file_mb"] = round(in_path.stat().st_size / (1024 * 1024), 4)
        stats["text_store_compressed_mb"] = text_store_mb
        return cls(
            dim=int(manifest["dim"]),
            ratio=int(manifest["ratio"]),
            budget_bytes=budget,
            packed_codes=packed,
            mu=mu,
            v_act=v_act,
            tiers=tiers,
            fwht_rounds=int(manifest["fwht_rounds"]),
            beta=float(manifest["beta"]),
            seed=int(manifest["seed"]),
            records=records,
            build_stats=stats,
            embed_model_name=str(manifest.get("embed_model_name", _DEFAULT_EMBED_MODEL)),
        )

    def stats(self) -> dict[str, Any]:
        """Return strictly anonymized structural and performance metrics (zero finding text)."""
        return {
            "n_vectors": int(len(self.packed_codes)),
            "dim": int(self.dim),
            "bytes_per_vec": int(self.budget_bytes),
            "ratio_nominal": int(self.ratio),
            **self.build_stats,
        }


def eval_cosine_sample(
    x_sample: np.ndarray,
    packed_sample: np.ndarray,
    mu: np.ndarray,
    v_act: np.ndarray,
    runtimes: list[_TierRuntime],
) -> float:
    """Reconstruct a small sample strictly from packed uint8 bytes to verify cosine fidelity."""
    n = len(x_sample)
    n_active = v_act.shape[0]
    scales = packed_sample[:, :2].copy().view(np.float16).reshape(n).astype(np.float32)
    payload = packed_sample[:, 2:]
    u_dec = np.zeros((n, n_active), dtype=np.float32)
    for rt in runtimes:
        codes = _unpack_tier_bytes(payload[:, rt.byte_start : rt.byte_end], rt.bits)
        vals = rt.centroids[codes]
        u_dec[:, rt.mode_start : rt.mode_end] = rt.plan.inverse(vals) if rt.plan is not None else vals
    x_hat = (u_dec * scales[:, None]) @ v_act + mu
    xn = np.linalg.norm(x_sample, axis=1)
    hn = np.linalg.norm(x_hat, axis=1)
    cos = np.sum(x_sample * x_hat, axis=1) / np.maximum(xn * hn, 1e-12)
    return float(np.mean(cos))


def build_and_save_default_index(ratio: int = 16, db_path: Path | None = None) -> dict[str, Any]:
    """Build, save to ~/.local/share/pinforge/, and return anonymized stats."""
    idx = CompressedVectorIndex.build_from_antigravity_db(db_path=db_path, ratio=ratio)
    out_path = idx.save(default_index_path(ratio))
    st = idx.stats()
    st["saved_filename"] = out_path.name
    st["permissions_octal"] = oct(out_path.stat().st_mode & 0o777)
    return st


__all__ = [
    "CompressedVectorIndex",
    "build_and_save_default_index",
    "default_index_path",
]
