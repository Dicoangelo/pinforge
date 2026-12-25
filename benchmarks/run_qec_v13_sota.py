"""PinForge QEC v1.3 SOTA & Ecosystem Benchmark Suite.

Suites:
  1. IBM `[[144, 12, 12]]` Gross Code R=12 circuit-level Z-sector (`936 x 8,784`)
     at p in {0.003, 0.004}, 5,000 unseen shots/cell:
       - Roffe `ldpc 2.4.1` `BP+OSD-7` (`osd_cs`, `osd_order=7`, `max_iter=60`)
       - Roffe `ldpc 2.4.1` `BP+LSD-0` (`lsd_0`, `lsd_order=0`, `max_iter=60`)
       - IBM `relay-bp 0.3.0` `RB1` (`stop_nconv=1`, `num_sets=60`)
       - IBM `relay-bp 0.3.0` `RB5` (`stop_nconv=5`, `num_sets=60`)
       - `PFv13-Fast` (native C++17, `scale=1.0`, `n_legs=24`, `max_solutions=3`)
       - `PFv13-HQ` (native C++17 adaptive, `scale=1.0`, `n_legs=60`, `max_solutions=5`,
         `low_wt_thresh=60`, `osd_cs_order=40`)
  2. Full coupled `X+Z` 12-round circuit-level `[[144, 12, 12]]` Gross Code
     (`1,728 x 67,608`, `369,360` nnz, 12 logical observables) at
     p in {0.001, 0.002, 0.003}, 500 unseen shots/cell:
       - Roffe `ldpc 2.4.1` `BP+LSD-0` (1T C++)
       - IBM `relay-bp 0.3.0` `RB1` (1T Rust)
       - `PFv13-Fast` (1T C++17 & 8T C++17)
       - Roffe `ldpc 2.4.1` `BP+OSD-7` (5-shot solo 1T timing probe)
  3. Live Google `sinter 1.16.0` `sinter.collect(...)` plugin verification using
     `PinForgeSinterDecoder`:
       - `surface_code:rotated_memory_x` (`d=5, p=0.005`) vs `pymatching`
       - `[[72, 12, 6]]` `R=6` full coupled `X+Z` circuit-level (`p=0.003`)

Outputs Ed25519 + RFC 6962 Merkle sealed `benchmarks/qec_v13_sota_results.json`.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ldpc
import numpy as np
import pymatching
import relay_bp
import sinter
import stim
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinforge.crypto import seal_ledger, verify_ledger, verify_ledger_report  # noqa: E402
from pinforge.missions.qldpc_circuit import (  # noqa: E402
    DEPTH7_SCHEDULES,
    LEGACY_V15_DEPTH7_SCHEDULE,
    Depth7Schedule,
    bits_to_u64_mask,
    build_bb_memory_circuit,
    compile_bb_circuit_dem,
    resolve_depth7_schedule,
    verify_bb_circuit_noiseless,
)
from pinforge.missions.stim_qec import (  # noqa: E402
    comparison_vs_baseline,
    wilson_ci_95,
)
from pinforge.native import (  # noqa: E402
    build_native,
    native_info,
    relay_bp_ensemble_osd_v13_batch,
)
from pinforge.sinter_decoder import PinForgeSinterDecoder  # noqa: E402

# Universal v1.3 presets (zero per-cell tuning).
PFV13_FAST_CONFIG: dict[str, Any] = {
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
}

PFV13_HQ_CONFIG: dict[str, Any] = {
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
    "low_wt_thresh": 60,
    "conv0_extra_legs": 6,
}

# Published baseline configurations (identical to v1.2, zero strawmanning).
LDPC_OSD7_CONFIG: dict[str, Any] = {
    "max_iter": 60,
    "bp_method": "minimum_sum",
    "ms_scaling_factor": 0.625,
    "schedule": "parallel",
    "osd_method": "osd_cs",
    "osd_order": 7,
}
LDPC_LSD0_CONFIG: dict[str, Any] = {
    "max_iter": 60,
    "bp_method": "minimum_sum",
    "ms_scaling_factor": 0.625,
    "schedule": "parallel",
    "lsd_method": "lsd_0",
    "lsd_order": 0,
}
RELAY_BP_COMMON_CONFIG: dict[str, Any] = {
    "alpha": None,
    "gamma0": 0.1,
    "pre_iter": 60,
    "num_sets": 60,
    "set_max_iter": 60,
    "gamma_dist_interval": (-0.24, 0.66),
    "stopping_criterion": "nconv",
    "seed": 0,
}

_WORKER_DEC: Any = None
_WORKER_OBS_MAT: np.ndarray | None = None
_WORKER_KIND: str = ""


def _init_worker(
    kind: str,
    h_data: np.ndarray,
    h_indices: np.ndarray,
    h_indptr: np.ndarray,
    h_shape: tuple[int, int],
    probs: np.ndarray,
    obs_matrix: np.ndarray,
    cfg: dict[str, Any],
) -> None:
    global _WORKER_DEC, _WORKER_OBS_MAT, _WORKER_KIND
    h_csc = csc_matrix((h_data, h_indices, h_indptr), shape=h_shape, dtype=np.uint8)
    _WORKER_OBS_MAT = obs_matrix
    _WORKER_KIND = kind
    if kind == "ldpc_osd7":
        _WORKER_DEC = ldpc.BpOsdDecoder(h_csc, error_channel=list(probs), **cfg)
    elif kind == "ldpc_lsd0":
        _WORKER_DEC = ldpc.BpLsdDecoder(h_csc, error_channel=list(probs), **cfg)
    elif kind == "relay_bp":
        _WORKER_DEC = relay_bp.RelayDecoderF32(h_csc, probs, **cfg)
    else:
        raise ValueError(f"Unknown worker kind: {kind!r}")


def _decode_chunk_worker(dets_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(dets_chunk.shape[0])
    assert _WORKER_OBS_MAT is not None
    obs_mat = _WORKER_OBS_MAT
    k_obs = int(obs_mat.shape[0])
    pred_bits = np.zeros((n, k_obs), dtype=np.uint8)
    conv = np.zeros(n, dtype=np.uint8)

    if _WORKER_KIND in ("ldpc_osd7", "ldpc_lsd0"):
        dec = _WORKER_DEC
        for i in range(n):
            err_vec = dec.decode(dets_chunk[i])
            pred_bits[i] = (obs_mat @ err_vec) & 1
            conv[i] = 1 if dec.converge else 0
    elif _WORKER_KIND == "relay_bp":
        res = _WORKER_DEC.decode_detailed_batch(dets_chunk)
        for i, item in enumerate(res):
            pred_bits[i] = (obs_mat @ item.decoding) & 1
            conv[i] = 1 if item.success else 0
    else:
        raise RuntimeError(f"Invalid worker kind {_WORKER_KIND!r}")
    return bits_to_u64_mask(pred_bits), conv


def _build_local_decoder(
    kind: str, h_csc: csc_matrix, probs: np.ndarray, cfg: dict[str, Any]
) -> Any:
    if kind == "ldpc_osd7":
        return ldpc.BpOsdDecoder(h_csc, error_channel=list(probs), **cfg)
    if kind == "ldpc_lsd0":
        return ldpc.BpLsdDecoder(h_csc, error_channel=list(probs), **cfg)
    if kind == "relay_bp":
        return relay_bp.RelayDecoderF32(h_csc, probs, **cfg)
    raise ValueError(f"Unknown decoder kind: {kind!r}")


def _run_external_decoder(
    kind: str,
    cfg: dict[str, Any],
    h_csc: csc_matrix,
    probs: np.ndarray,
    obs_matrix: np.ndarray,
    dets_u8: np.ndarray,
    *,
    timing_shots: int,
    n_stat_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Time strictly solo 1-thread on prefix slice, then finish remaining shots."""
    n_total = int(dets_u8.shape[0])
    t_n = min(n_total, int(timing_shots))
    k_obs = int(obs_matrix.shape[0])

    dec = _build_local_decoder(kind, h_csc, probs, cfg)
    prefix_bits = np.zeros((t_n, k_obs), dtype=np.uint8)
    prefix_conv = np.zeros(t_n, dtype=np.uint8)

    t0 = time.perf_counter()
    if kind in ("ldpc_osd7", "ldpc_lsd0"):
        for i in range(t_n):
            err_vec = dec.decode(dets_u8[i])
            prefix_bits[i] = (obs_matrix @ err_vec) & 1
            prefix_conv[i] = 1 if dec.converge else 0
    else:
        res = dec.decode_detailed_batch(dets_u8[:t_n])
        for i, item in enumerate(res):
            prefix_bits[i] = (obs_matrix @ item.decoding) & 1
            prefix_conv[i] = 1 if item.success else 0
    dt_prefix = time.perf_counter() - t0
    us_1t = float(dt_prefix * 1e6 / max(t_n, 1))
    prefix_mask = bits_to_u64_mask(prefix_bits)

    if t_n >= n_total:
        return prefix_mask, prefix_conv, us_1t, t_n

    rem_dets = dets_u8[t_n:]
    n_rem = int(rem_dets.shape[0])
    est_rem_s = (us_1t * n_rem) / 1e6

    if est_rem_s <= 2.0 or n_stat_workers <= 1 or n_rem < 32:
        rem_bits = np.zeros((n_rem, k_obs), dtype=np.uint8)
        rem_conv = np.zeros(n_rem, dtype=np.uint8)
        if kind in ("ldpc_osd7", "ldpc_lsd0"):
            for i in range(n_rem):
                err_vec = dec.decode(rem_dets[i])
                rem_bits[i] = (obs_matrix @ err_vec) & 1
                rem_conv[i] = 1 if dec.converge else 0
        else:
            res = dec.decode_detailed_batch(rem_dets)
            for i, item in enumerate(res):
                rem_bits[i] = (obs_matrix @ item.decoding) & 1
                rem_conv[i] = 1 if item.success else 0
        rem_mask = bits_to_u64_mask(rem_bits)
    else:
        n_chunks = min(n_rem, n_stat_workers * 4)
        chunks = [np.ascontiguousarray(c) for c in np.array_split(rem_dets, n_chunks) if len(c) > 0]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_stat_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(
                kind,
                h_csc.data,
                h_csc.indices,
                h_csc.indptr,
                h_csc.shape,
                probs,
                obs_matrix,
                cfg,
            ),
        ) as ex:
            parts = list(ex.map(_decode_chunk_worker, chunks))
        rem_mask = np.concatenate([p[0] for p in parts])
        rem_conv = np.concatenate([p[1] for p in parts])

    return (
        np.concatenate([prefix_mask, rem_mask]),
        np.concatenate([prefix_conv, rem_conv]),
        us_1t,
        t_n,
    )


def _block_stats(
    true_mask: np.ndarray,
    pred_mask: np.ndarray,
    conv_arr: np.ndarray,
    *,
    rounds: int,
    k_obs: int,
    us_1t: float,
    timed_shots: int,
    us_8t: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    shots = int(len(true_mask))
    err_bits = (pred_mask != true_mask).astype(np.uint8)
    n_err = int(np.sum(err_bits))
    p_l = float(n_err / max(shots, 1))
    lo, hi = wilson_ci_95(n_err, shots)
    per_round = float(1.0 - (1.0 - min(max(p_l, 0.0), 1.0)) ** (1.0 / max(rounds, 1)))
    diff_mask = pred_mask ^ true_mask
    qubit_errs = 0
    tmp = diff_mask.copy()
    while np.any(tmp):
        qubit_errs += int(np.sum(tmp & np.uint64(1)))
        tmp >>= np.uint64(1)
    out: dict[str, Any] = {
        "errors": n_err,
        "shots": shots,
        "block_error_rate": p_l,
        "per_round_error_rate": per_round,
        "per_logical_qubit_error_rate": float(qubit_errs / max(shots * k_obs, 1)),
        "wilson_95_ci": [lo, hi],
        "bp_convergence_rate": float(np.mean(conv_arr == 1)),
        "exact_syndrome_rate": float(np.mean(conv_arr >= 1)),
        "latency_us_per_shot_1t": float(us_1t),
        "timed_shots_1t": int(timed_shots),
    }
    if us_8t is not None:
        out["latency_us_per_shot_8t"] = float(us_8t)
    if extra:
        out.update(extra)
    return out


def _compare_block(
    true_mask: np.ndarray, peer_mask: np.ndarray, pf_mask: np.ndarray
) -> dict[str, Any]:
    true_ok = np.zeros(len(true_mask), dtype=np.uint8)
    peer_err = (peer_mask != true_mask).astype(np.uint8)
    pf_err = (pf_mask != true_mask).astype(np.uint8)
    return comparison_vs_baseline(true_ok, peer_err, pf_err)


def _cell_seed(base_seed: int, tag: int, p: float) -> int:
    return int(base_seed) + int(tag) * 100_003 + int(round(p * 1_000_000))


def _run_pinforge_variant(
    dem: Any,
    dets: np.ndarray,
    cfg: dict[str, Any],
    *,
    seed: int,
    t_1t: int,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, int]]:
    t_n = min(int(dets.shape[0]), int(t_1t))
    t0 = time.perf_counter()
    relay_bp_ensemble_osd_v13_batch(
        dets[:t_n],
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        H_cols_bp=dem.H_cols_bp,
        max_rank=dem.n_det,
        base_order=dem.base_order,
        seed=seed,
        n_threads=1,
        **cfg,
    )
    us_1t = float((time.perf_counter() - t0) * 1e6 / max(t_n, 1))

    t1 = time.perf_counter()
    pred_m, status, diag = relay_bp_ensemble_osd_v13_batch(
        dets,
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        H_cols_bp=dem.H_cols_bp,
        max_rank=dem.n_det,
        base_order=dem.base_order,
        seed=seed,
        n_threads=8,
        **cfg,
    )
    us_8t = float((time.perf_counter() - t1) * 1e6 / max(int(dets.shape[0]), 1))
    return pred_m, status, us_1t, us_8t, diag


def _run_suite1_gross_z(
    *,
    shots: int,
    error_rates: tuple[float, ...],
    base_seed: int,
    n_stat_workers: int,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    verif = verify_bb_circuit_noiseless(
        "gross_144", rounds=12, schedule=cnot_schedule, noiseless_shots=1000
    )
    print(
        f"\n=== Suite 1: [[144,12,12]] R=12 Z-sector ({shots} shots/cell) | "
        f"noiseless_flips={verif['noiseless_detector_flips']}/{verif['noiseless_observable_flips']} ===",
        flush=True,
    )

    cells: list[dict[str, Any]] = []
    agg_true: list[np.ndarray] = []
    agg_preds: dict[str, list[np.ndarray]] = {
        "ldpc_bp_osd7": [],
        "ldpc_bp_lsd0": [],
        "ibm_relay_bp_s1": [],
        "ibm_relay_bp_s5": [],
        "pinforge_v13_fast": [],
        "pinforge_v13_hq": [],
    }

    for p in error_rates:
        dem = compile_bb_circuit_dem(
            "gross_144", p, rounds=12, sector="Z", schedule=cnot_schedule, verify_noiseless=False
        )
        cseed = _cell_seed(base_seed, 14412, p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_z = np.ascontiguousarray(dets_all[:, dem.detector_indices], dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        t_pf = min(shots, 200 if p <= 0.003 else 120)
        t_osd = min(shots, 50 if p <= 0.003 else 40)
        t_lsd = min(shots, 80 if p <= 0.003 else 60)
        t_rb1 = min(shots, 120 if p <= 0.003 else 80)
        t_rb5 = min(shots, 100 if p <= 0.003 else 80)

        pff_m, pff_st, pff_1t, pff_8t, pff_diag = _run_pinforge_variant(
            dem, dets_z, PFV13_FAST_CONFIG, seed=cseed, t_1t=t_pf
        )
        pfh_m, pfh_st, pfh_1t, pfh_8t, pfh_diag = _run_pinforge_variant(
            dem, dets_z, PFV13_HQ_CONFIG, seed=cseed, t_1t=t_pf
        )
        osd_m, osd_c, osd_1t, osd_tn = _run_external_decoder(
            "ldpc_osd7",
            LDPC_OSD7_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_osd,
            n_stat_workers=n_stat_workers,
        )
        lsd_m, lsd_c, lsd_1t, lsd_tn = _run_external_decoder(
            "ldpc_lsd0",
            LDPC_LSD0_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_lsd,
            n_stat_workers=n_stat_workers,
        )
        rb1_m, rb1_c, rb1_1t, rb1_tn = _run_external_decoder(
            "relay_bp",
            {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 1},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_rb1,
            n_stat_workers=n_stat_workers,
        )
        rb5_m, rb5_c, rb5_1t, rb5_tn = _run_external_decoder(
            "relay_bp",
            {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 5},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_rb5,
            n_stat_workers=n_stat_workers,
        )

        dec_entries = {
            "ldpc_bp_osd7": _block_stats(
                true_m, osd_m, osd_c, rounds=12, k_obs=12, us_1t=osd_1t, timed_shots=osd_tn
            ),
            "ldpc_bp_lsd0": _block_stats(
                true_m, lsd_m, lsd_c, rounds=12, k_obs=12, us_1t=lsd_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats(
                true_m, rb1_m, rb1_c, rounds=12, k_obs=12, us_1t=rb1_1t, timed_shots=rb1_tn
            ),
            "ibm_relay_bp_s5": _block_stats(
                true_m, rb5_m, rb5_c, rounds=12, k_obs=12, us_1t=rb5_1t, timed_shots=rb5_tn
            ),
            "pinforge_v13_fast": _block_stats(
                true_m,
                pff_m,
                pff_st,
                rounds=12,
                k_obs=12,
                us_1t=pff_1t,
                timed_shots=t_pf,
                us_8t=pff_8t,
                extra={
                    "diagnostics": pff_diag,
                    "osd_fallback_fraction": float(pff_diag["n_osd_called"] / max(shots, 1)),
                    "avg_legs_per_shot": float(pff_diag["total_legs_run"] / max(shots, 1)),
                    "fast_exit_fraction": float(pff_diag["n_fast_exits"] / max(shots, 1)),
                },
            ),
            "pinforge_v13_hq": _block_stats(
                true_m,
                pfh_m,
                pfh_st,
                rounds=12,
                k_obs=12,
                us_1t=pfh_1t,
                timed_shots=t_pf,
                us_8t=pfh_8t,
                extra={
                    "diagnostics": pfh_diag,
                    "osd_fallback_fraction": float(pfh_diag["n_osd_called"] / max(shots, 1)),
                    "avg_legs_per_shot": float(pfh_diag["total_legs_run"] / max(shots, 1)),
                    "fast_exit_fraction": float(pfh_diag["n_fast_exits"] / max(shots, 1)),
                },
            ),
        }

        speedups_1t = {
            "hq_vs_osd7": float(osd_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb5": float(rb5_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb1": float(rb1_1t / max(pfh_1t, 1e-9)),
            "fast_vs_osd7": float(osd_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb5": float(rb5_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb1": float(rb1_1t / max(pff_1t, 1e-9)),
            "fast_vs_lsd0": float(lsd_1t / max(pff_1t, 1e-9)),
        }
        mcnemar_hq = {
            "vs_ldpc_bp_osd7": _compare_block(true_m, osd_m, pfh_m),
            "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pfh_m),
            "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pfh_m),
            "vs_ibm_relay_bp_s5": _compare_block(true_m, rb5_m, pfh_m),
            "vs_pinforge_v13_fast": _compare_block(true_m, pff_m, pfh_m),
        }
        mcnemar_fast = {
            "vs_ldpc_bp_osd7": _compare_block(true_m, osd_m, pff_m),
            "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pff_m),
            "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pff_m),
            "vs_ibm_relay_bp_s5": _compare_block(true_m, rb5_m, pff_m),
        }

        agg_true.append(true_m)
        agg_preds["ldpc_bp_osd7"].append(osd_m)
        agg_preds["ldpc_bp_lsd0"].append(lsd_m)
        agg_preds["ibm_relay_bp_s1"].append(rb1_m)
        agg_preds["ibm_relay_bp_s5"].append(rb5_m)
        agg_preds["pinforge_v13_fast"].append(pff_m)
        agg_preds["pinforge_v13_hq"].append(pfh_m)

        cells.append(
            {
                "code": "gross_144",
                "rounds": 12,
                "sector": "Z",
                "p": float(p),
                "shots": int(shots),
                "seed": cseed,
                "n_det": dem.n_det,
                "n_err": dem.n_err,
                "nnz": int(dem.H_csc.nnz),
                "avg_detector_weight": float(dets_z.sum(axis=1).mean()),
                "decoders": dec_entries,
                "speedups_1t": speedups_1t,
                "pairwise_mcnemar_hq": mcnemar_hq,
                "pairwise_mcnemar_fast": mcnemar_fast,
            }
        )
        s_pff = dec_entries["pinforge_v13_fast"]
        s_pfh = dec_entries["pinforge_v13_hq"]
        print(
            f"[gross144 Z p={p:.3f} n={shots}] "
            f"OSD7={dec_entries['ldpc_bp_osd7']['block_error_rate']:.4f} ({osd_1t:.0f}us) | "
            f"LSD0={dec_entries['ldpc_bp_lsd0']['block_error_rate']:.4f} ({lsd_1t:.0f}us) | "
            f"RB1={dec_entries['ibm_relay_bp_s1']['block_error_rate']:.4f} ({rb1_1t:.0f}us) | "
            f"RB5={dec_entries['ibm_relay_bp_s5']['block_error_rate']:.4f} ({rb5_1t:.0f}us) | "
            f"PF-Fast={s_pff['block_error_rate']:.4f} "
            f"(1T={pff_1t:.0f}us 8T={pff_8t:.0f}us exact={s_pff['exact_syndrome_rate']:.4f}) | "
            f"PF-HQ={s_pfh['block_error_rate']:.4f} "
            f"(1T={pfh_1t:.0f}us 8T={pfh_8t:.0f}us osd={s_pfh['osd_fallback_fraction']:.4f} "
            f"exact={s_pfh['exact_syndrome_rate']:.4f})",
            flush=True,
        )

    all_t = np.concatenate(agg_true)
    pfh_all = np.concatenate(agg_preds["pinforge_v13_hq"])
    pff_all = np.concatenate(agg_preds["pinforge_v13_fast"])
    return {
        "code": "gross_144",
        "rounds": 12,
        "sector": "Z",
        "circuit_verification": verif,
        "error_rates": [float(x) for x in error_rates],
        "shots_per_cell": int(shots),
        "total_shots": int(len(all_t)),
        "pooled_mcnemar_hq": {
            f"vs_{k}": _compare_block(all_t, np.concatenate(v), pfh_all)
            for k, v in agg_preds.items()
            if k != "pinforge_v13_hq"
        },
        "pooled_mcnemar_fast": {
            f"vs_{k}": _compare_block(all_t, np.concatenate(v), pff_all)
            for k, v in agg_preds.items()
            if k not in ("pinforge_v13_fast", "pinforge_v13_hq")
        },
        "cells": cells,
    }


def _run_suite2_gross_xz(
    *,
    shots: int,
    error_rates: tuple[float, ...],
    base_seed: int,
    n_stat_workers: int,
    osd7_probe_shots: int = 5,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    print(
        f"\n=== Suite 2: Full Coupled X+Z Gross Code 1,728 x 67,608 ({shots} shots/cell) ===",
        flush=True,
    )
    cells: list[dict[str, Any]] = []
    agg_true: list[np.ndarray] = []
    agg_preds: dict[str, list[np.ndarray]] = {
        "ldpc_bp_lsd0": [],
        "ibm_relay_bp_s1": [],
        "pinforge_v13_fast": [],
    }

    for p in error_rates:
        t_dem = time.perf_counter()
        dem = compile_bb_circuit_dem(
            "gross_144", p, rounds=12, sector="XZ", schedule=cnot_schedule, verify_noiseless=False
        )
        dem_s = time.perf_counter() - t_dem
        cseed = _cell_seed(base_seed, 14499, p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_xz = np.ascontiguousarray(dets_all, dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        t_pf = min(shots, 40 if p <= 0.002 else 25)
        t_rb1 = min(shots, 30 if p <= 0.002 else 20)
        t_lsd = min(shots, 15 if p <= 0.002 else 10)

        pf_m, pf_st, pf_1t, pf_8t, pf_diag = _run_pinforge_variant(
            dem, dets_xz, PFV13_FAST_CONFIG, seed=cseed, t_1t=t_pf
        )
        rb1_m, rb1_c, rb1_1t, rb1_tn = _run_external_decoder(
            "relay_bp",
            {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 1},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_xz,
            timing_shots=t_rb1,
            n_stat_workers=n_stat_workers,
        )
        lsd_m, lsd_c, lsd_1t, lsd_tn = _run_external_decoder(
            "ldpc_lsd0",
            LDPC_LSD0_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_xz,
            timing_shots=t_lsd,
            n_stat_workers=n_stat_workers,
        )

        # Solo timing probe for global BP+OSD-7 on 67,608 columns.
        n_probe = min(shots, int(osd7_probe_shots))
        osd_dec = ldpc.BpOsdDecoder(dem.H_csc, error_channel=list(dem.probs), **LDPC_OSD7_CONFIG)
        osd_errs = 0
        osd_convs = 0
        t_osd0 = time.perf_counter()
        for idx in range(n_probe):
            ev = osd_dec.decode(dets_xz[idx])
            osd_convs += int(osd_dec.converge)
            if np.any(((dem.obs_matrix @ ev) & 1) != obs_all[idx]):
                osd_errs += 1
        osd_1t = float((time.perf_counter() - t_osd0) * 1e6 / max(n_probe, 1))

        dec_entries = {
            "ldpc_bp_osd7_probe": {
                "errors": int(osd_errs),
                "shots": int(n_probe),
                "bp_convergence_rate": float(osd_convs / max(n_probe, 1)),
                "latency_us_per_shot_1t": osd_1t,
            },
            "ldpc_bp_lsd0": _block_stats(
                true_m, lsd_m, lsd_c, rounds=12, k_obs=12, us_1t=lsd_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats(
                true_m, rb1_m, rb1_c, rounds=12, k_obs=12, us_1t=rb1_1t, timed_shots=rb1_tn
            ),
            "pinforge_v13_fast": _block_stats(
                true_m,
                pf_m,
                pf_st,
                rounds=12,
                k_obs=12,
                us_1t=pf_1t,
                timed_shots=t_pf,
                us_8t=pf_8t,
                extra={
                    "diagnostics": pf_diag,
                    "osd_fallback_fraction": float(pf_diag["n_osd_called"] / max(shots, 1)),
                    "avg_legs_per_shot": float(pf_diag["total_legs_run"] / max(shots, 1)),
                },
            ),
        }

        agg_true.append(true_m)
        agg_preds["ldpc_bp_lsd0"].append(lsd_m)
        agg_preds["ibm_relay_bp_s1"].append(rb1_m)
        agg_preds["pinforge_v13_fast"].append(pf_m)

        cells.append(
            {
                "code": "gross_144",
                "rounds": 12,
                "sector": "XZ_joint",
                "p": float(p),
                "shots": int(shots),
                "seed": cseed,
                "dem_compile_seconds": float(dem_s),
                "n_det": dem.n_det,
                "n_err": dem.n_err,
                "nnz": int(dem.H_csc.nnz),
                "n_obs": int(dem.n_obs),
                "avg_detector_weight": float(dets_xz.sum(axis=1).mean()),
                "h_cols_bp_bytes": int(dem.H_cols_bp.nbytes),
                "decoders": dec_entries,
                "speedups_1t": {
                    "pf_vs_osd7_probe": float(osd_1t / max(pf_1t, 1e-9)),
                    "pf_vs_lsd0": float(lsd_1t / max(pf_1t, 1e-9)),
                    "pf_vs_rb1": float(rb1_1t / max(pf_1t, 1e-9)),
                },
                "pairwise_mcnemar": {
                    "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pf_m),
                    "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pf_m),
                },
            }
        )
        print(
            f"[gross144 XZ {dem.n_det}x{dem.n_err} p={p:.3f} n={shots}] "
            f"OSD7({n_probe})={osd_1t:.0f}us ({osd_errs}/{n_probe}) | "
            f"LSD0={dec_entries['ldpc_bp_lsd0']['block_error_rate']:.4f} ({lsd_1t:.0f}us) | "
            f"RB1={dec_entries['ibm_relay_bp_s1']['block_error_rate']:.4f} ({rb1_1t:.0f}us) | "
            f"PFv13={dec_entries['pinforge_v13_fast']['block_error_rate']:.4f} "
            f"(1T={pf_1t:.0f}us 8T={pf_8t:.0f}us "
            f"exact={dec_entries['pinforge_v13_fast']['exact_syndrome_rate']:.4f})",
            flush=True,
        )

    all_t = np.concatenate(agg_true)
    pf_all = np.concatenate(agg_preds["pinforge_v13_fast"])
    return {
        "code": "gross_144",
        "rounds": 12,
        "sector": "XZ_joint",
        "error_rates": [float(x) for x in error_rates],
        "shots_per_cell": int(shots),
        "total_shots": int(len(all_t)),
        "pooled_mcnemar": {
            f"vs_{k}": _compare_block(all_t, np.concatenate(v), pf_all)
            for k, v in agg_preds.items()
            if k != "pinforge_v13_fast"
        },
        "cells": cells,
    }


def _run_suite3_sinter_plugin(
    *,
    surface_shots: int = 5000,
    bb72_shots: int = 500,
    num_workers: int = 4,
) -> dict[str, Any]:
    print(
        f"\n=== Suite 3: Live Google sinter {sinter.__version__} plugin verification ===",
        flush=True,
    )
    surf_circ = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.005,
        after_reset_flip_probability=0.005,
        before_measure_flip_probability=0.005,
        before_round_data_depolarization=0.005,
    )
    bb72_circ = build_bb_memory_circuit("bb_72", 0.003, rounds=6, schedule=LEGACY_V15_DEPTH7_SCHEDULE)

    # Confirm honestly that PyMatching rejects the non-graphlike qLDPC circuit.
    pymatching_bb72_error: str | None = None
    try:
        dem72 = bb72_circ.detector_error_model(decompose_errors=True)
        pymatching.Matching.from_detector_error_model(dem72)
    except Exception as exc:
        pymatching_bb72_error = f"{type(exc).__name__}: {exc}"

    custom_decoders = {
        "pinforge": PinForgeSinterDecoder(preset="hq", seed=2026, n_threads=1),
        "pinforge_fast": PinForgeSinterDecoder(preset="fast", seed=2026, n_threads=1),
    }

    t0 = time.perf_counter()
    surf_stats = sinter.collect(
        tasks=[
            sinter.Task(
                circuit=surf_circ,
                decoder="pymatching",
                json_metadata={"code": "surface_code:rotated_memory_x", "d": 5, "p": 0.005},
            ),
            sinter.Task(
                circuit=surf_circ,
                decoder="pinforge",
                json_metadata={"code": "surface_code:rotated_memory_x", "d": 5, "p": 0.005},
            ),
            sinter.Task(
                circuit=surf_circ,
                decoder="pinforge_fast",
                json_metadata={"code": "surface_code:rotated_memory_x", "d": 5, "p": 0.005},
            ),
        ],
        custom_decoders=custom_decoders,
        max_shots=int(surface_shots),
        num_workers=int(num_workers),
    )
    surf_s = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    bb72_stats = sinter.collect(
        tasks=[
            sinter.Task(
                circuit=bb72_circ,
                decoder="pinforge",
                json_metadata={"code": "bb_72_r6_joint_xz", "p": 0.003},
            ),
            sinter.Task(
                circuit=bb72_circ,
                decoder="pinforge_fast",
                json_metadata={"code": "bb_72_r6_joint_xz", "p": 0.003},
            ),
        ],
        custom_decoders=custom_decoders,
        max_shots=int(bb72_shots),
        num_workers=int(num_workers),
    )
    bb72_s = float(time.perf_counter() - t1)

    def _serialize_stat(st: sinter.TaskStats) -> dict[str, Any]:
        ler = float(st.errors / max(st.shots, 1))
        lo, hi = wilson_ci_95(int(st.errors), int(st.shots))
        return {
            "decoder": st.decoder,
            "strong_id": st.strong_id,
            "shots": int(st.shots),
            "errors": int(st.errors),
            "discards": int(st.discards),
            "error_rate": ler,
            "wilson_95_ci": [lo, hi],
            "seconds": float(st.seconds),
            "json_metadata": st.json_metadata,
        }

    surf_records = [_serialize_stat(s) for s in surf_stats]
    bb72_records = [_serialize_stat(s) for s in bb72_stats]
    for rec in surf_records + bb72_records:
        print(
            f"[sinter] {rec['json_metadata']['code']:32s} | {rec['decoder']:14s} | "
            f"err={rec['errors']}/{rec['shots']} ({rec['error_rate']:.5f}) | "
            f"s={rec['seconds']:.2f}",
            flush=True,
        )
    return {
        "sinter_version": sinter.__version__,
        "num_workers": int(num_workers),
        "surface_d5_p0005": {
            "wall_seconds": surf_s,
            "tasks": surf_records,
        },
        "bb72_r6_joint_xz_p0003": {
            "wall_seconds": bb72_s,
            "pymatching_error": pymatching_bb72_error,
            "tasks": bb72_records,
        },
    }


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PinForge QEC v1.3 SOTA benchmark suite.")
    parser.add_argument("--gross-z-shots", type=int, default=5000)
    parser.add_argument("--gross-xz-shots", type=int, default=500)
    parser.add_argument("--osd7-probe-shots", type=int, default=5)
    parser.add_argument("--sinter-surface-shots", type=int, default=5000)
    parser.add_argument("--sinter-bb72-shots", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sinter-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261301)
    parser.add_argument(
        "--schedule",
        choices=tuple(DEPTH7_SCHEDULES.keys()),
        default="legacy-v15",
        help="Depth-7 BB CNOT schedule (default: legacy-v15 for exact Receipt #7 reproduction).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "qec_v13_sota_results.json",
    )
    args = parser.parse_args()
    _, cnot_sched = resolve_depth7_schedule(args.schedule)

    t_start = time.perf_counter()
    if build_native(force=False) is None:
        raise RuntimeError("Failed to compile native C++17 cavity_core library.")
    n_info = native_info()
    print(f"[native] {n_info}", flush=True)

    suite1 = _run_suite1_gross_z(
        shots=args.gross_z_shots,
        error_rates=(0.003, 0.004),
        base_seed=args.seed,
        n_stat_workers=args.workers,
        cnot_schedule=cnot_sched,
    )
    suite2 = _run_suite2_gross_xz(
        shots=args.gross_xz_shots,
        error_rates=(0.001, 0.002, 0.003),
        base_seed=args.seed + 50_000,
        n_stat_workers=args.workers,
        osd7_probe_shots=args.osd7_probe_shots,
        cnot_schedule=cnot_sched,
    )
    suite3 = _run_suite3_sinter_plugin(
        surface_shots=args.sinter_surface_shots,
        bb72_shots=args.sinter_bb72_shots,
        num_workers=args.sinter_workers,
    )
    elapsed_s = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "mission": "pinforge_qec_v13_sota_arena",
        "version": "1.3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "sinter": sinter.__version__,
            "ldpc": _pkg_version("ldpc"),
            "relay_bp": _pkg_version("relay-bp"),
            "numpy": np.__version__,
            "native_cpp": n_info,
        },
        "decoder_configs": {
            "pinforge_v13_fast": PFV13_FAST_CONFIG,
            "pinforge_v13_hq": PFV13_HQ_CONFIG,
            "ldpc_bp_osd7": LDPC_OSD7_CONFIG,
            "ldpc_bp_lsd0": LDPC_LSD0_CONFIG,
            "ibm_relay_bp_common": RELAY_BP_COMMON_CONFIG,
        },
        "methodology_and_latency_disclosure": (
            "All decoders in every benchmark cell evaluate the exact identical "
            "(H_circuit, prior_p, obs_matrix, detection_events, observable_flips) "
            "generated by unmodified Google Stim 1.16.0. BB qLDPC circuits use the "
            "verified depth-7 CNOT syndrome-extraction schedule with uniform circuit-level "
            "depolarizing noise on resets, measurements, CX gates, and idle qubits. "
            "Suite 1 evaluates 5,000 unseen shots/cell of the [[144,12,12]] R=12 Z-sector "
            "DEM (936 x 8,784) comparing Roffe ldpc BP+OSD-7, BP+LSD-0, IBM relay-bp RB1/RB5, "
            "PFv13-Fast, and adaptive PFv13-HQ. Suite 2 evaluates 500 unseen shots/cell "
            "of the full coupled X+Z [[144,12,12]] R=12 DEM (1,728 x 67,608, 369,360 nnz, "
            "12 observables) plus a 5-shot solo timing probe of global BP+OSD-7. Suite 3 "
            "runs Google sinter.collect live with PinForgeSinterDecoder across multiple "
            "worker processes on surface_code:rotated_memory_x (d=5, p=0.005) alongside "
            "pymatching and on the full coupled X+Z [[72,12,6]] R=6 circuit (p=0.003). "
            "All 1-thread us/shot timings are measured solo and uncontended on a deterministic "
            "prefix slice before launching any parallel pool; parallel pools accelerate only "
            "remaining statistical shots for slow single-threaded baselines."
        ),
        "suite_1_gross144_r12_z": suite1,
        "suite_2_gross144_r12_joint_xz": suite2,
        "suite_3_sinter_plugin_live": suite3,
        "total_runtime_seconds": elapsed_s,
    }

    sealed = seal_ledger(payload, key_id="pinforge-qec-v13-sota")
    if not verify_ledger(sealed):
        raise RuntimeError("Sealed qec_v13_sota_results.json failed Ed25519/Merkle verification.")
    tampered = copy.deepcopy(sealed)
    tampered["version"] = "tampered"
    if verify_ledger_report(tampered)["valid"]:
        raise RuntimeError("Tamper check unexpectedly passed!")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[sealed] {args.output} | runtime={elapsed_s:.1f}s | "
        f"merkle_root={sealed['merkle_root']} | tamper_rejected=True",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
