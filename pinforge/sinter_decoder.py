"""Drop-in Google Sinter decoder plugin backed by native C++17 PinForge-CavityOSD.

Usage:
    import sinter
    from pinforge.sinter_decoder import PinForgeSinterDecoder

    stats = sinter.collect(
        tasks=tasks,
        decoders=["pinforge"],
        custom_decoders={"pinforge": PinForgeSinterDecoder(preset="hq")},
        max_shots=10_000,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sinter
import stim

from pinforge.native import (
    cpp_available,
    relay_bp_ensemble_osd_batch,
    relay_bp_ensemble_osd_v13_batch,
)

# Universal presets validated across IBM BB qLDPC and Google surface codes.
PINFORGE_SINTER_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "n_legs": 24,
        "leg0_iters": 30,
        "leg_iters": 24,
        "max_solutions": 3,
        "scale": 1.00,
        "damping": 0.0,
        "gamma0": 0.10,
        "gamma_low": -0.24,
        "gamma_high": 0.66,
        "in_iter_mem": True,
        "energy_gate": 999.0,
        "dirty_eps": 0.05,
        "llr_clip": 30.0,
        "use_osd_fallback": True,
        "osd_cs_order": 24,
        "osd_cs_max_weight": 4,
        "osd_rank_mode": 1,
        "use_sparse_leg0": False,
        "low_wt_thresh": 0,
        "conv0_extra_legs": 6,
    },
    "hq": {
        "n_legs": 60,
        "leg0_iters": 40,
        "leg_iters": 32,
        "max_solutions": 5,
        "scale": 1.00,
        "damping": 0.0,
        "gamma0": 0.10,
        "gamma_low": -0.24,
        "gamma_high": 0.66,
        "in_iter_mem": True,
        "energy_gate": 999.0,
        "dirty_eps": 0.05,
        "llr_clip": 30.0,
        "use_osd_fallback": True,
        "osd_cs_order": 40,
        "osd_cs_max_weight": 4,
        "osd_rank_mode": 1,
        "use_sparse_leg0": False,
        "low_wt_thresh": 24,
        "conv0_extra_legs": 6,
    },
}


@dataclass
class CompiledDEMGraph:
    """CSR and bitpacked parity-check representation of a Stim DetectorErrorModel."""

    n_det: int
    n_err: int
    n_obs: int
    prior_llr: np.ndarray
    obs_mask: np.ndarray
    c_ptr: np.ndarray
    c_idx: np.ndarray
    edge_v: np.ndarray
    v_cptr: np.ndarray
    v_checks: np.ndarray
    H_cols_bp: np.ndarray | None
    base_order: np.ndarray
    dropped_zero_det_errors: int


def compile_dem_to_graph(
    dem: stim.DetectorErrorModel,
    *,
    need_h_cols_bp: bool = True,
) -> CompiledDEMGraph:
    """Convert any Stim DetectorErrorModel (hypergraph or graphlike) into CSR + bitpacked arrays.

    Preserves full hyperedges by ignoring Stim decomposition separator targets (`^`),
    merges duplicate `(detector_support, observable_mask)` mechanisms with exact
    independent parity combination `p0 * (1 - p) + p * (1 - p0)`, and supports up to
    64 logical observables via `uint64` bitmasks.
    """
    n_det = int(dem.num_detectors)
    n_obs = int(dem.num_observables)
    if n_obs > 64:
        raise ValueError(
            f"PinForgeSinterDecoder supports at most 64 logical observables per DEM, got {n_obs}."
        )

    flat = dem.flattened()
    merged: dict[tuple[frozenset[int], int], float] = {}
    dropped_zero_det = 0

    for inst in flat:
        if inst.type != "error":
            continue
        prob = float(inst.args_copy()[0])
        if prob <= 0.0:
            continue
        dets: set[int] = set()
        obs_m = 0
        for tgt in inst.targets_copy():
            if tgt.is_relative_detector_id():
                vid = int(tgt.val)
                if vid in dets:
                    dets.remove(vid)
                else:
                    dets.add(vid)
            elif tgt.is_logical_observable_id():
                obs_m ^= 1 << int(tgt.val)
        if not dets:
            dropped_zero_det += 1
            continue
        ekey = (frozenset(dets), obs_m)
        prev = merged.get(ekey)
        if prev is None:
            merged[ekey] = prob
        else:
            merged[ekey] = prev * (1.0 - prob) + prob * (1.0 - prev)

    n_err = len(merged)
    if n_det == 0 or n_err == 0:
        empty_i32 = np.zeros(0, dtype=np.int32)
        return CompiledDEMGraph(
            n_det=n_det,
            n_err=0,
            n_obs=n_obs,
            prior_llr=np.zeros(0, dtype=np.float32),
            obs_mask=np.zeros(0, dtype=np.uint64),
            c_ptr=np.zeros(n_det + 1, dtype=np.int32),
            c_idx=empty_i32,
            edge_v=empty_i32,
            v_cptr=np.zeros(1, dtype=np.int32),
            v_checks=empty_i32,
            H_cols_bp=(
                np.zeros((0, max(1, (n_det + 63) // 64)), dtype=np.uint64)
                if need_h_cols_bp
                else None
            ),
            base_order=np.arange(n_det, dtype=np.int32),
            dropped_zero_det_errors=dropped_zero_det,
        )

    probs = np.empty(n_err, dtype=np.float64)
    obs_mask = np.empty(n_err, dtype=np.uint64)
    c_counts = np.zeros(n_det, dtype=np.int32)
    v_cptr = np.zeros(n_err + 1, dtype=np.int32)

    # First pass: collect probabilities, observable masks, and degree counts.
    keys = list(merged.keys())
    total_edges = 0
    for ei, (dets_fs, om) in enumerate(keys):
        probs[ei] = merged[keys[ei]]
        obs_mask[ei] = om
        total_edges += len(dets_fs)
        v_cptr[ei + 1] = total_edges
        for d_id in dets_fs:
            c_counts[d_id] += 1

    probs = np.clip(probs, 1e-12, 0.5 - 1e-12)
    prior_llr = np.log((1.0 - probs) / probs).astype(np.float32)

    c_ptr = np.zeros(n_det + 1, dtype=np.int32)
    np.cumsum(c_counts, out=c_ptr[1:])
    c_cursor = c_ptr[:-1].copy()

    c_idx = np.empty(total_edges, dtype=np.int32)
    edge_v = np.empty(total_edges, dtype=np.int32)
    v_checks = np.empty(total_edges, dtype=np.int32)

    h_cols_bp: np.ndarray | None = None
    if need_h_cols_bp:
        n_words = max(1, (n_det + 63) // 64)
        h_cols_bp = np.zeros((n_err, n_words), dtype=np.uint64)

    # Second pass: fill CSR arrays and optional uint64 bitpacked columns directly.
    k_edge = 0
    for ei, (dets_fs, _) in enumerate(keys):
        for d_id in sorted(dets_fs):
            edge_v[k_edge] = ei
            v_checks[k_edge] = d_id
            pos = int(c_cursor[d_id])
            c_idx[pos] = k_edge
            c_cursor[d_id] = pos + 1
            if h_cols_bp is not None:
                h_cols_bp[ei, d_id >> 6] |= np.uint64(1) << np.uint64(d_id & 63)
            k_edge += 1

    return CompiledDEMGraph(
        n_det=n_det,
        n_err=n_err,
        n_obs=n_obs,
        prior_llr=prior_llr,
        obs_mask=obs_mask,
        c_ptr=c_ptr,
        c_idx=c_idx,
        edge_v=edge_v,
        v_cptr=v_cptr,
        v_checks=v_checks,
        H_cols_bp=h_cols_bp,
        base_order=np.arange(n_det, dtype=np.int32),
        dropped_zero_det_errors=dropped_zero_det,
    )


class PinForgeCompiledDecoder(sinter.CompiledDecoder):
    """Compiled PinForge-CavityOSD decoder bound to a single Stim DetectorErrorModel."""

    def __init__(
        self,
        graph: CompiledDEMGraph,
        config: dict[str, Any],
        *,
        seed: int = 2026,
        n_threads: int = 1,
        use_v13: bool = True,
    ) -> None:
        self._graph = graph
        self._config = dict(config)
        self._seed = int(seed)
        self._n_threads = max(1, int(n_threads))
        self._use_v13 = bool(use_v13)
        self._num_det_bytes = (graph.n_det + 7) // 8
        self._num_obs_bytes = (graph.n_obs + 7) // 8
        self.last_stats: dict[str, int] = {}

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: np.ndarray,
    ) -> np.ndarray:
        """Decode bit-packed little-endian detection events into observable predictions."""
        data = np.asarray(bit_packed_detection_event_data, dtype=np.uint8)
        n_shots = int(data.shape[0])
        if n_shots == 0 or self._num_obs_bytes == 0:
            return np.zeros((n_shots, self._num_obs_bytes), dtype=np.uint8)

        g = self._graph
        if g.n_det == 0 or g.n_err == 0:
            return np.zeros((n_shots, self._num_obs_bytes), dtype=np.uint8)

        if data.shape[1] != self._num_det_bytes:
            raise ValueError(
                f"Expected {self._num_det_bytes} packed detector bytes, got {data.shape[1]}."
            )

        dets_u8 = np.ascontiguousarray(
            np.unpackbits(data, axis=1, count=g.n_det, bitorder="little"),
            dtype=np.uint8,
        )

        if self._use_v13:
            out_mask, _, stats = relay_bp_ensemble_osd_v13_batch(
                dets_u8,
                g.n_det,
                g.n_err,
                g.prior_llr,
                g.obs_mask,
                g.c_ptr,
                g.c_idx,
                g.edge_v,
                g.v_cptr,
                g.v_checks,
                H_cols_bp=g.H_cols_bp,
                max_rank=g.n_det,
                base_order=g.base_order,
                seed=self._seed,
                n_threads=self._n_threads,
                **self._config,
            )
        else:
            v12_cfg = {
                k: v
                for k, v in self._config.items()
                if k not in ("low_wt_thresh", "conv0_extra_legs")
            }
            out_mask, _, stats = relay_bp_ensemble_osd_batch(
                dets_u8,
                g.n_det,
                g.n_err,
                g.prior_llr,
                g.obs_mask,
                g.c_ptr,
                g.c_idx,
                g.edge_v,
                g.v_cptr,
                g.v_checks,
                H_cols_bp=g.H_cols_bp,
                max_rank=g.n_det,
                base_order=g.base_order,
                seed=self._seed,
                n_threads=self._n_threads,
                **v12_cfg,
            )
        self.last_stats = stats

        packed_obs = np.empty((n_shots, self._num_obs_bytes), dtype=np.uint8)
        for byte_idx in range(self._num_obs_bytes):
            packed_obs[:, byte_idx] = (
                (out_mask >> np.uint64(8 * byte_idx)) & np.uint64(0xFF)
            ).astype(np.uint8)
        return packed_obs


class PinForgeSinterDecoder(sinter.Decoder):
    """Picklable Google Sinter decoder plugin backed by PinForge-CavityOSD C++17.

    Pass directly to `sinter.collect(..., custom_decoders={"pinforge": PinForgeSinterDecoder()})`.
    """

    def __init__(
        self,
        preset: str = "hq",
        *,
        seed: int = 2026,
        n_threads: int = 1,
        use_v13: bool = True,
        **overrides: Any,
    ) -> None:
        if preset not in PINFORGE_SINTER_PRESETS:
            valid = ", ".join(sorted(PINFORGE_SINTER_PRESETS))
            raise ValueError(f"Unknown preset {preset!r}; expected one of: {valid}")
        cfg = dict(PINFORGE_SINTER_PRESETS[preset])
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown PinForgeSinterDecoder override keys: {sorted(unknown)}")
        cfg.update(overrides)
        self.preset = str(preset)
        self.seed = int(seed)
        self.n_threads = max(1, int(n_threads))
        self.use_v13 = bool(use_v13)
        self.config: dict[str, Any] = cfg

    def compile_decoder_for_dem(
        self,
        *,
        dem: stim.DetectorErrorModel,
    ) -> PinForgeCompiledDecoder:
        """Compile a native C++17 PinForge-CavityOSD decoder for the given DEM."""
        if not cpp_available():
            raise RuntimeError("Native C++17 PinForge cavity_core library is unavailable.")
        need_bp = bool(self.config.get("use_osd_fallback", True))
        graph = compile_dem_to_graph(dem, need_h_cols_bp=need_bp)
        return PinForgeCompiledDecoder(
            graph,
            self.config,
            seed=self.seed,
            n_threads=self.n_threads,
            use_v13=self.use_v13,
        )


__all__ = [
    "CompiledDEMGraph",
    "PINFORGE_SINTER_PRESETS",
    "PinForgeCompiledDecoder",
    "PinForgeSinterDecoder",
    "compile_dem_to_graph",
]
