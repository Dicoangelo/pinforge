"""PinForge QEC v1.2 SOTA Arena: Full circuit-level IBM BB qLDPC & Surface Codes.

Runs an unforgiving, apples-to-apples head-to-head on identical `(H_circuit,
prior_p, obs_matrix, detection_events, observable_flips)` across all four
installed QEC SOTA decoder families:
  - Google `stim 1.16.0` + `pymatching 2.4.0` (MWPM & CorrMWPM; surface codes)
  - Roffe C++ `ldpc 2.4.1` `BpOsdDecoder` (`minimum_sum`, `ms_scaling_factor=0.625`,
    `max_iter=60`, `schedule="parallel"`, `osd_method="osd_cs"`, `osd_order=7`)
  - Roffe C++ `ldpc 2.4.1` `BpLsdDecoder` (`minimum_sum`, `ms_scaling_factor=0.625`,
    `max_iter=60`, `schedule="parallel"`, `lsd_method="lsd_0"`, `lsd_order=0`)
  - IBM Quantum Rust `relay-bp 0.3.0` (`RelayDecoderF32`, `alpha=None`,
    `gamma0=0.1`, `pre_iter=60`, `num_sets=60`, `set_max_iter=60`,
    `gamma_dist_interval=(-0.24, 0.66)`, tested at BOTH `stop_nconv=1` and
    IBM Sinter default `stop_nconv=5`)
  - `PinForge-CavityOSD v1.2` (native C++17 per-iteration disordered-memory
    Relay-BP + ensemble-averaged cavity marginal ranking + bitpacked uint64_t
    GF(2) OSD-CS order-1..4 sweep; measured both 1-thread & 8-thread)

Suites:
  - Suite A: IBM `[[72, 12, 6]]` exact depth-7 CNOT R=6 circuit-level Z-sector
             DEM (`252 x 2232`), p in {0.001, 0.002, 0.003, 0.004, 0.005},
             5,000 unseen shots/cell.
  - Suite B: IBM `[[144, 12, 12]]` Gross Code exact depth-7 CNOT R=12
             circuit-level Z-sector DEM (`936 x 8784`), p in {0.001, 0.002,
             0.003, 0.004}, 3,000 unseen shots/cell.
  - Suite C: Google `surface_code:rotated_memory_x` d in {5, 7} x p in
             {0.003, 0.005}, 10,000 unseen shots/cell (all 6 decoders).
  - Suite D: Full joint `X+Z` coupled circuit-level DEM sanity check on
             `[[72, 12, 6]]` R=6 p=0.003 (`432 x 16308`, 200 shots).
  - Suite E: v1.2 algorithmic ablation (`[[72, 12, 6]]` R=6 p=0.005, 2,000 shots).

Outputs Ed25519 + RFC 6962 Merkle sealed `benchmarks/qec_sota_v12_results.json`.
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
    compile_bb_circuit_dem,
    resolve_depth7_schedule,
    verify_bb_circuit_noiseless,
)
from pinforge.missions.stim_qec import (  # noqa: E402
    comparison_vs_baseline,
    compile_stim_dem,
    decode_pymatching_corr,
    decode_pymatching_mwpm,
    wilson_ci_95,
)
from pinforge.native import (  # noqa: E402
    build_native,
    native_info,
    relay_bp_ensemble_osd_batch,
)

# Single universal PinForge-CavityOSD v1.2 config across all suites (zero per-cell tuning).
PINFORGE_V12_CONFIG: dict[str, Any] = {
    "n_legs": 24,
    "leg0_iters": 30,
    "leg_iters": 24,
    "max_solutions": 3,
    "scale": 0.90,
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
}

# Published baseline configurations (zero strawmanning).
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

# Worker process globals for parallel statistical evaluation (never used for solo 1T timing).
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
    """Time strictly solo 1-thread on prefix slice, then finish remaining shots cleanly.

    Returns `(pred_mask, conv_u8, solo_1t_us_per_shot, timed_shots)`.
    """
    n_total = int(dets_u8.shape[0])
    t_n = min(n_total, int(timing_shots))
    k_obs = int(obs_matrix.shape[0])

    dec = _build_local_decoder(kind, h_csc, probs, cfg)
    prefix_bits = np.zeros((t_n, k_obs), dtype=np.uint8)
    prefix_conv = np.zeros(t_n, dtype=np.uint8)

    # Strictly solo uncontended 1-thread wall-clock measurement.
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
        # Parallelize ONLY the remaining statistical shots across isolated spawned processes.
        # Predictions are bit-identical; reported latency remains strictly solo 1T `us_1t`.
        n_chunks = min(n_rem, n_stat_workers * 4)
        chunks = [np.ascontiguousarray(c) for c in np.array_split(rem_dets, n_chunks) if len(c) > 0]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_stat_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(kind, h_csc.data, h_csc.indices, h_csc.indptr, h_csc.shape, probs, obs_matrix, cfg),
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


def _compare_block(true_mask: np.ndarray, peer_mask: np.ndarray, pf_mask: np.ndarray) -> dict[str, Any]:
    true_ok = np.zeros(len(true_mask), dtype=np.uint8)
    peer_err = (peer_mask != true_mask).astype(np.uint8)
    pf_err = (pf_mask != true_mask).astype(np.uint8)
    return comparison_vs_baseline(true_ok, peer_err, pf_err)


def _cell_seed(base_seed: int, tag: int, p: float) -> int:
    return int(base_seed) + int(tag) * 100_003 + int(round(p * 1_000_000))


def _run_bb_suite(
    code_name: str,
    rounds: int,
    error_rates: tuple[float, ...],
    shots: int,
    base_seed: int,
    *,
    include_relay_s5: bool = True,
    n_stat_workers: int = 8,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    verif = verify_bb_circuit_noiseless(
        code_name, rounds=rounds, schedule=cnot_schedule, noiseless_shots=1000
    )
    print(
        f"\n[verify] {verif['label']} R={rounds} | qubits={verif['num_qubits']} "
        f"det={verif['num_detectors']} obs={verif['num_observables']} "
        f"noiseless_flips={verif['noiseless_detector_flips']}/{verif['noiseless_observable_flips']} "
        f"rank(HZ;LZ)={verif['rank_hz_stacked_lz']} (rank_HZ={verif['rank_hz']}+12)",
        flush=True,
    )

    cells: list[dict[str, Any]] = []
    agg_true: list[np.ndarray] = []
    agg_preds: dict[str, list[np.ndarray]] = {
        "ldpc_bp_osd7": [],
        "ldpc_bp_lsd0": [],
        "ibm_relay_bp_s1": [],
        "pinforge_cavity_osd_v12": [],
    }
    if include_relay_s5:
        agg_preds["ibm_relay_bp_s5"] = []

    for p in error_rates:
        dem = compile_bb_circuit_dem(
            code_name, p, rounds=rounds, sector="Z", schedule=cnot_schedule, verify_noiseless=False
        )
        cseed = _cell_seed(base_seed, rounds * 100 + len(code_name), p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_z = np.ascontiguousarray(dets_all[:, dem.detector_indices], dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        # Conservative solo 1T timing slice sizes so timing stays clean and fast.
        if code_name == "bb_72":
            t_ldpc = min(shots, 300 if p <= 0.003 else 150)
            t_relay = min(shots, 500 if p <= 0.003 else 250)
            t_pf1 = min(shots, 500 if p <= 0.003 else 250)
        else:
            t_ldpc = min(shots, 120 if p <= 0.002 else (60 if p <= 0.003 else 30))
            t_relay = min(shots, 200 if p <= 0.002 else (100 if p <= 0.003 else 60))
            t_pf1 = min(shots, 200 if p <= 0.002 else (100 if p <= 0.003 else 60))

        # 1. Solo 1T uncontended timing for PinForge-CavityOSD v1.2
        t0 = time.perf_counter()
        relay_bp_ensemble_osd_batch(
            dets_z[:t_pf1], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
            dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
            H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
            base_order=dem.base_order, seed=cseed, n_threads=1, **PINFORGE_V12_CONFIG,
        )
        pf_us_1t = float((time.perf_counter() - t0) * 1e6 / max(t_pf1, 1))

        # 2. Full-batch 8T PinForge-CavityOSD v1.2
        t1 = time.perf_counter()
        pf_m, pf_st, pf_diag = relay_bp_ensemble_osd_batch(
            dets_z, dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
            dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
            H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
            base_order=dem.base_order, seed=cseed, n_threads=8, **PINFORGE_V12_CONFIG,
        )
        pf_us_8t = float((time.perf_counter() - t1) * 1e6 / max(shots, 1))

        # 3. Roffe ldpc BpOsdDecoder (osd_cs, ord=7)
        osd_m, osd_c, osd_us_1t, osd_tn = _run_external_decoder(
            "ldpc_osd7", LDPC_OSD7_CONFIG, dem.H_csc, dem.probs, dem.obs_matrix, dets_z,
            timing_shots=t_ldpc, n_stat_workers=n_stat_workers,
        )
        # 4. Roffe ldpc BpLsdDecoder (lsd_0, ord=0)
        lsd_m, lsd_c, lsd_us_1t, lsd_tn = _run_external_decoder(
            "ldpc_lsd0", LDPC_LSD0_CONFIG, dem.H_csc, dem.probs, dem.obs_matrix, dets_z,
            timing_shots=t_ldpc, n_stat_workers=n_stat_workers,
        )
        # 5. IBM relay-bp 0.3.0 (stop_nconv=1)
        rb1_cfg = {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 1}
        rb1_m, rb1_c, rb1_us_1t, rb1_tn = _run_external_decoder(
            "relay_bp", rb1_cfg, dem.H_csc, dem.probs, dem.obs_matrix, dets_z,
            timing_shots=t_relay, n_stat_workers=n_stat_workers,
        )

        dec_entries: dict[str, Any] = {
            "ldpc_bp_osd7": _block_stats(
                true_m, osd_m, osd_c, rounds=rounds, k_obs=dem.n_obs, us_1t=osd_us_1t, timed_shots=osd_tn
            ),
            "ldpc_bp_lsd0": _block_stats(
                true_m, lsd_m, lsd_c, rounds=rounds, k_obs=dem.n_obs, us_1t=lsd_us_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats(
                true_m, rb1_m, rb1_c, rounds=rounds, k_obs=dem.n_obs, us_1t=rb1_us_1t, timed_shots=rb1_tn
            ),
            "pinforge_cavity_osd_v12": _block_stats(
                true_m, pf_m, pf_st, rounds=rounds, k_obs=dem.n_obs,
                us_1t=pf_us_1t, timed_shots=t_pf1, us_8t=pf_us_8t,
                extra={
                    "diagnostics": pf_diag,
                    "osd_fallback_fraction": float(pf_diag["n_osd_called"] / max(shots, 1)),
                    "avg_legs_per_shot": float(pf_diag["total_legs_run"] / max(shots, 1)),
                },
            ),
        }
        vs_peers: dict[str, Any] = {
            "vs_ldpc_bp_osd7": _compare_block(true_m, osd_m, pf_m),
            "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pf_m),
            "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pf_m),
        }

        if include_relay_s5:
            rb5_cfg = {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 5}
            rb5_m, rb5_c, rb5_us_1t, rb5_tn = _run_external_decoder(
                "relay_bp", rb5_cfg, dem.H_csc, dem.probs, dem.obs_matrix, dets_z,
                timing_shots=t_relay, n_stat_workers=n_stat_workers,
            )
            dec_entries["ibm_relay_bp_s5"] = _block_stats(
                true_m, rb5_m, rb5_c, rounds=rounds, k_obs=dem.n_obs, us_1t=rb5_us_1t, timed_shots=rb5_tn
            )
            vs_peers["vs_ibm_relay_bp_s5"] = _compare_block(true_m, rb5_m, pf_m)
            agg_preds["ibm_relay_bp_s5"].append(rb5_m)

        agg_true.append(true_m)
        agg_preds["ldpc_bp_osd7"].append(osd_m)
        agg_preds["ldpc_bp_lsd0"].append(lsd_m)
        agg_preds["ibm_relay_bp_s1"].append(rb1_m)
        agg_preds["pinforge_cavity_osd_v12"].append(pf_m)

        cell = {
            "code": code_name,
            "label": dem.label,
            "rounds": rounds,
            "sector": "Z",
            "p": float(p),
            "shots": int(shots),
            "seed": cseed,
            "n_det": dem.n_det,
            "n_err": dem.n_err,
            "nnz": int(dem.H_csc.nnz),
            "full_joint_dem_shape": [dem.full_num_detectors, dem.full_num_dem_errors],
            "dropped_zero_det_errors": dem.dropped_zero_det_errors,
            "avg_detector_weight": float(dets_z.sum(axis=1).mean()),
            "degree_histogram": dem.degree_histogram,
            "decoders": dec_entries,
            "pairwise_mcnemar": vs_peers,
        }
        cells.append(cell)

        s_osd = dec_entries["ldpc_bp_osd7"]
        s_lsd = dec_entries["ldpc_bp_lsd0"]
        s_rb1 = dec_entries["ibm_relay_bp_s1"]
        s_pf = dec_entries["pinforge_cavity_osd_v12"]
        rb5_str = ""
        if include_relay_s5:
            s_rb5 = dec_entries["ibm_relay_bp_s5"]
            rb5_str = (
                f" | RB5={s_rb5['block_error_rate']:.4f} "
                f"(conv={s_rb5['bp_convergence_rate']:.3f} 1T={s_rb5['latency_us_per_shot_1t']:.0f}us)"
            )
        print(
            f"[{code_name} R={rounds}] p={p:.3f} ({shots}) | "
            f"OSD7={s_osd['block_error_rate']:.4f} "
            f"(conv={s_osd['bp_convergence_rate']:.3f} 1T={s_osd['latency_us_per_shot_1t']:.0f}us) | "
            f"LSD0={s_lsd['block_error_rate']:.4f} (1T={s_lsd['latency_us_per_shot_1t']:.0f}us) | "
            f"RB1={s_rb1['block_error_rate']:.4f} "
            f"(conv={s_rb1['bp_convergence_rate']:.3f} 1T={s_rb1['latency_us_per_shot_1t']:.0f}us)"
            f"{rb5_str} | "
            f"PFv12={s_pf['block_error_rate']:.4f} (rnd={s_pf['per_round_error_rate']:.5f} "
            f"osd={s_pf['osd_fallback_fraction']:.3f} 1T={s_pf['latency_us_per_shot_1t']:.0f}us "
            f"8T={s_pf['latency_us_per_shot_8t']:.0f}us)",
            flush=True,
        )

    all_t = np.concatenate(agg_true)
    pf_all = np.concatenate(agg_preds["pinforge_cavity_osd_v12"])
    pooled_vs = {
        f"vs_{k}": _compare_block(all_t, np.concatenate(v), pf_all)
        for k, v in agg_preds.items()
        if k != "pinforge_cavity_osd_v12"
    }
    return {
        "code": code_name,
        "label": verif["label"],
        "rounds": rounds,
        "sector": "Z",
        "circuit_verification": verif,
        "error_rates": [float(x) for x in error_rates],
        "shots_per_cell": int(shots),
        "total_shots": int(len(all_t)),
        "pooled_pairwise_mcnemar": pooled_vs,
        "cells": cells,
    }


def _run_surface_suite(
    distances: tuple[int, ...],
    error_rates: tuple[float, ...],
    shots: int,
    base_seed: int,
    *,
    n_stat_workers: int = 8,
) -> dict[str, Any]:
    print("\n=== Suite C: Google surface_code:rotated_memory_x (all 6 decoders) ===", flush=True)
    cells: list[dict[str, Any]] = []
    for d in distances:
        for p in error_rates:
            dem = compile_stim_dem(d, p)
            rows: list[int] = []
            cols: list[int] = []
            for ei in range(dem.n_err):
                for q in range(int(dem.v_cptr[ei]), int(dem.v_cptr[ei + 1])):
                    rows.append(int(dem.v_checks[q]))
                    cols.append(ei)
            h_csc = csc_matrix(
                (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                shape=(dem.n_det, dem.n_err),
                dtype=np.uint8,
            )
            probs = np.clip(
                1.0 / (1.0 + np.exp(dem.prior_llr.astype(np.float64))), 1e-12, 0.5 - 1e-12
            )
            obs_matrix = dem.obs_vec.reshape(1, -1).astype(np.uint8)

            cseed = _cell_seed(base_seed, 9000 + d, p)
            dets_raw, obs_raw = dem.circuit.compile_detector_sampler(seed=cseed).sample(
                shots, separate_observables=True
            )
            dets_u8 = np.ascontiguousarray(dets_raw, dtype=np.uint8)
            obs1 = np.ascontiguousarray(obs_raw[:, 0], dtype=np.uint8)
            true_m = obs1.astype(np.uint64)

            mwpm_p, mwpm_us = decode_pymatching_mwpm(dem, dets_u8)
            corr_p, corr_us = decode_pymatching_corr(dem, dets_u8)
            mwpm_m = mwpm_p.astype(np.uint64)
            corr_m = corr_p.astype(np.uint64)

            t_ldpc = min(shots, 400 if d == 5 else 150)
            t_relay = min(shots, 600 if d == 5 else 200)
            t_pf1 = min(shots, 600 if d == 5 else 200)

            t0 = time.perf_counter()
            relay_bp_ensemble_osd_batch(
                dets_u8[:t_pf1], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
                dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
                H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
                base_order=dem.base_order, seed=cseed, n_threads=1, **PINFORGE_V12_CONFIG,
            )
            pf_us_1t = float((time.perf_counter() - t0) * 1e6 / max(t_pf1, 1))

            t1 = time.perf_counter()
            pf_m_raw, pf_st, pf_diag = relay_bp_ensemble_osd_batch(
                dets_u8, dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
                dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
                H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
                base_order=dem.base_order, seed=cseed, n_threads=8, **PINFORGE_V12_CONFIG,
            )
            pf_us_8t = float((time.perf_counter() - t1) * 1e6 / max(shots, 1))
            pf_m = (pf_m_raw & np.uint64(1))

            osd_m, osd_c, osd_us_1t, osd_tn = _run_external_decoder(
                "ldpc_osd7", LDPC_OSD7_CONFIG, h_csc, probs, obs_matrix, dets_u8,
                timing_shots=t_ldpc, n_stat_workers=n_stat_workers,
            )
            lsd_m, lsd_c, lsd_us_1t, lsd_tn = _run_external_decoder(
                "ldpc_lsd0", LDPC_LSD0_CONFIG, h_csc, probs, obs_matrix, dets_u8,
                timing_shots=t_ldpc, n_stat_workers=n_stat_workers,
            )
            rb1_cfg = {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 1}
            rb1_m, rb1_c, rb1_us_1t, rb1_tn = _run_external_decoder(
                "relay_bp", rb1_cfg, h_csc, probs, obs_matrix, dets_u8,
                timing_shots=t_relay, n_stat_workers=n_stat_workers,
            )

            ones = np.ones(shots, dtype=np.uint8)
            dec_entries = {
                "pymatching_mwpm": _block_stats(
                    true_m, mwpm_m, ones, rounds=d, k_obs=1, us_1t=mwpm_us, timed_shots=shots
                ),
                "pymatching_corr": _block_stats(
                    true_m, corr_m, ones, rounds=d, k_obs=1, us_1t=corr_us, timed_shots=shots
                ),
                "ldpc_bp_osd7": _block_stats(
                    true_m, osd_m, osd_c, rounds=d, k_obs=1, us_1t=osd_us_1t, timed_shots=osd_tn
                ),
                "ldpc_bp_lsd0": _block_stats(
                    true_m, lsd_m, lsd_c, rounds=d, k_obs=1, us_1t=lsd_us_1t, timed_shots=lsd_tn
                ),
                "ibm_relay_bp_s1": _block_stats(
                    true_m, rb1_m, rb1_c, rounds=d, k_obs=1, us_1t=rb1_us_1t, timed_shots=rb1_tn
                ),
                "pinforge_cavity_osd_v12": _block_stats(
                    true_m, pf_m, pf_st, rounds=d, k_obs=1,
                    us_1t=pf_us_1t, timed_shots=t_pf1, us_8t=pf_us_8t,
                    extra={"diagnostics": pf_diag},
                ),
            }
            vs_peers = {
                "vs_pymatching_mwpm": _compare_block(true_m, mwpm_m, pf_m),
                "vs_pymatching_corr": _compare_block(true_m, corr_m, pf_m),
                "vs_ldpc_bp_osd7": _compare_block(true_m, osd_m, pf_m),
                "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pf_m),
                "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pf_m),
            }
            cells.append(
                {
                    "distance": d,
                    "rounds": d,
                    "p": float(p),
                    "shots": int(shots),
                    "seed": cseed,
                    "n_det": dem.n_det,
                    "n_err": dem.n_err,
                    "nnz": int(h_csc.nnz),
                    "decoders": dec_entries,
                    "pairwise_mcnemar": vs_peers,
                }
            )
            print(
                f"[surf d={d}] p={p:.3f} ({shots}) | "
                f"MWPM={dec_entries['pymatching_mwpm']['block_error_rate']:.5f} ({mwpm_us:.1f}us) | "
                f"Corr={dec_entries['pymatching_corr']['block_error_rate']:.5f} ({corr_us:.1f}us) | "
                f"OSD7={dec_entries['ldpc_bp_osd7']['block_error_rate']:.5f} ({osd_us_1t:.0f}us) | "
                f"LSD0={dec_entries['ldpc_bp_lsd0']['block_error_rate']:.5f} ({lsd_us_1t:.0f}us) | "
                f"RB1={dec_entries['ibm_relay_bp_s1']['block_error_rate']:.5f} ({rb1_us_1t:.0f}us) | "
                f"PFv12={dec_entries['pinforge_cavity_osd_v12']['block_error_rate']:.5f} "
                f"(1T={pf_us_1t:.0f}us 8T={pf_us_8t:.0f}us)",
                flush=True,
            )
    return {
        "benchmark_task": "surface_code:rotated_memory_x",
        "distances": list(distances),
        "error_rates": [float(x) for x in error_rates],
        "shots_per_cell": int(shots),
        "total_shots": int(shots * len(distances) * len(error_rates)),
        "cells": cells,
    }


def _run_joint_xz_sanity_check(
    base_seed: int,
    shots: int = 200,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    """Verify full coupled X+Z circuit-level DEM (`432 x 16,308`) head-to-head."""
    print(f"\n=== Suite D: Joint X+Z coupled DEM [[72,12,6]] R=6 p=0.003 ({shots} shots) ===", flush=True)
    dem = compile_bb_circuit_dem(
        "bb_72", 0.003, rounds=6, sector="XZ", schedule=cnot_schedule, verify_noiseless=False
    )
    dets, obs = dem.circuit.compile_detector_sampler(seed=base_seed + 77).sample(
        shots, separate_observables=True
    )
    dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
    true_m = bits_to_u64_mask(obs)

    t0 = time.perf_counter()
    pf_m, pf_st, pf_diag = relay_bp_ensemble_osd_batch(
        dets_u8[:40], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
        dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
        H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
        base_order=dem.base_order, seed=base_seed + 77, n_threads=1, **PINFORGE_V12_CONFIG,
    )
    pf_us_1t = float((time.perf_counter() - t0) * 1e6 / 40)
    t1 = time.perf_counter()
    pf_m, pf_st, pf_diag = relay_bp_ensemble_osd_batch(
        dets_u8, dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
        dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
        H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
        base_order=dem.base_order, seed=base_seed + 77, n_threads=8, **PINFORGE_V12_CONFIG,
    )
    pf_us_8t = float((time.perf_counter() - t1) * 1e6 / shots)

    lsd_m, lsd_c, lsd_us_1t, lsd_tn = _run_external_decoder(
        "ldpc_lsd0", LDPC_LSD0_CONFIG, dem.H_csc, dem.probs, dem.obs_matrix, dets_u8,
        timing_shots=50, n_stat_workers=8,
    )
    rb1_cfg = {**RELAY_BP_COMMON_CONFIG, "stop_nconv": 1}
    rb1_m, rb1_c, rb1_us_1t, rb1_tn = _run_external_decoder(
        "relay_bp", rb1_cfg, dem.H_csc, dem.probs, dem.obs_matrix, dets_u8,
        timing_shots=50, n_stat_workers=8,
    )
    # Time 10 shots of ldpc BpOsd7 solo (for honest latency disclosure without stalling suite).
    osd_dec = ldpc.BpOsdDecoder(dem.H_csc, error_channel=list(dem.probs), **LDPC_OSD7_CONFIG)
    t_osd = time.perf_counter()
    osd_errs = 0
    osd_convs = 0
    for i in range(10):
        ev = osd_dec.decode(dets_u8[i])
        osd_convs += int(osd_dec.converge)
        if np.any(((dem.obs_matrix @ ev) & 1) != obs[i]):
            osd_errs += 1
    osd_us_10 = float((time.perf_counter() - t_osd) * 1e6 / 10)

    out = {
        "code": "bb_72",
        "rounds": 6,
        "sector": "XZ_joint",
        "p": 0.003,
        "shots": shots,
        "n_det": dem.n_det,
        "n_err": dem.n_err,
        "nnz": int(dem.H_csc.nnz),
        "decoders": {
            "ldpc_bp_osd7_10shot_probe": {
                "errors": osd_errs,
                "shots": 10,
                "bp_convergence_rate": float(osd_convs / 10),
                "latency_us_per_shot_1t": osd_us_10,
            },
            "ldpc_bp_lsd0": _block_stats(
                true_m, lsd_m, lsd_c, rounds=6, k_obs=12, us_1t=lsd_us_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats(
                true_m, rb1_m, rb1_c, rounds=6, k_obs=12, us_1t=rb1_us_1t, timed_shots=rb1_tn
            ),
            "pinforge_cavity_osd_v12": _block_stats(
                true_m, pf_m, pf_st, rounds=6, k_obs=12,
                us_1t=pf_us_1t, timed_shots=40, us_8t=pf_us_8t,
                extra={"diagnostics": pf_diag},
            ),
        },
        "pairwise_mcnemar": {
            "vs_ldpc_bp_lsd0": _compare_block(true_m, lsd_m, pf_m),
            "vs_ibm_relay_bp_s1": _compare_block(true_m, rb1_m, pf_m),
        },
    }
    print(
        f"[XZ joint] OSD7(10)={osd_us_10:.0f}us ({osd_errs}/10) | "
        f"LSD0={out['decoders']['ldpc_bp_lsd0']['block_error_rate']:.4f} ({lsd_us_1t:.0f}us) | "
        f"RB1={out['decoders']['ibm_relay_bp_s1']['block_error_rate']:.4f} ({rb1_us_1t:.0f}us) | "
        f"PFv12={out['decoders']['pinforge_cavity_osd_v12']['block_error_rate']:.4f} "
        f"(1T={pf_us_1t:.0f}us 8T={pf_us_8t:.0f}us)",
        flush=True,
    )
    return out


def _run_v12_ablation(
    base_seed: int,
    shots: int = 2000,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    """Isolate gains from per-iteration disordered memory-BP and ensemble OSD-CS."""
    print(f"\n=== Suite E: v1.2 Ablation on [[72,12,6]] R=6 p=0.005 ({shots} shots) ===", flush=True)
    dem = compile_bb_circuit_dem(
        "bb_72", 0.005, rounds=6, sector="Z", schedule=cnot_schedule, verify_noiseless=False
    )
    dets, obs = dem.circuit.compile_detector_sampler(seed=base_seed + 555).sample(
        shots, separate_observables=True
    )
    dz = np.ascontiguousarray(dets[:, dem.detector_indices], dtype=np.uint8)
    true_m = bits_to_u64_mask(obs)

    variants = {
        "v11_between_leg_mem_no_osd": {
            **PINFORGE_V12_CONFIG,
            "gamma0": 0.0,
            "in_iter_mem": False,
            "use_osd_fallback": False,
        },
        "v12_in_iter_mem_no_osd": {
            **PINFORGE_V12_CONFIG,
            "use_osd_fallback": False,
        },
        "v12_full_ensemble_osd_cs": dict(PINFORGE_V12_CONFIG),
    }
    res: dict[str, Any] = {}
    masks: dict[str, np.ndarray] = {}
    for name, cfg in variants.items():
        t0 = time.perf_counter()
        pm, st, diag = relay_bp_ensemble_osd_batch(
            dz[:400], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
            dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
            H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
            base_order=dem.base_order, seed=base_seed + 555, n_threads=1, **cfg,
        )
        us_1t = float((time.perf_counter() - t0) * 1e6 / 400)
        t1 = time.perf_counter()
        pm, st, diag = relay_bp_ensemble_osd_batch(
            dz, dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
            dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
            H_cols_bp=dem.H_cols_bp, max_rank=dem.n_det,
            base_order=dem.base_order, seed=base_seed + 555, n_threads=8, **cfg,
        )
        us_8t = float((time.perf_counter() - t1) * 1e6 / shots)
        masks[name] = pm
        res[name] = _block_stats(
            true_m, pm, st, rounds=6, k_obs=12, us_1t=us_1t, timed_shots=400, us_8t=us_8t,
            extra={
                "diagnostics": diag,
                "avg_legs_per_shot": float(diag["total_legs_run"] / max(shots, 1)),
            },
        )
        print(
            f"[ablation] {name:28s} | err={res[name]['block_error_rate']:.4f} "
            f"bp_conv={res[name]['bp_convergence_rate']:.4f} "
            f"exact_syn={res[name]['exact_syndrome_rate']:.4f} "
            f"1T={us_1t:.0f}us 8T={us_8t:.0f}us legs={res[name]['avg_legs_per_shot']:.2f}",
            flush=True,
        )

    return {
        "code": "bb_72",
        "rounds": 6,
        "sector": "Z",
        "p": 0.005,
        "shots": shots,
        "variants": res,
        "mcnemar_full_vs_v11_no_osd": _compare_block(
            true_m, masks["v11_between_leg_mem_no_osd"], masks["v12_full_ensemble_osd_cs"]
        ),
        "mcnemar_full_vs_v12_no_osd": _compare_block(
            true_m, masks["v12_in_iter_mem_no_osd"], masks["v12_full_ensemble_osd_cs"]
        ),
    }


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PinForge QEC v1.2 SOTA Arena benchmark.")
    parser.add_argument("--bb72-shots", type=int, default=5000)
    parser.add_argument("--gross-shots", type=int, default=3000)
    parser.add_argument("--surface-shots", type=int, default=10000)
    parser.add_argument("--xz-shots", type=int, default=200)
    parser.add_argument("--ablation-shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-relay-s5-gross", action="store_true")
    parser.add_argument(
        "--schedule",
        choices=tuple(DEPTH7_SCHEDULES.keys()),
        default="legacy-v15",
        help="Depth-7 BB CNOT schedule (default: legacy-v15 for exact Receipt #5 reproduction).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "qec_sota_v12_results.json",
    )
    args = parser.parse_args()
    _, cnot_sched = resolve_depth7_schedule(args.schedule)

    t_start = time.perf_counter()
    if build_native(force=False) is None:
        raise RuntimeError("Failed to compile native C++17 cavity_core library.")
    n_info = native_info()
    print(f"[native] {n_info}", flush=True)

    suite_a = _run_bb_suite(
        "bb_72",
        rounds=6,
        error_rates=(0.001, 0.002, 0.003, 0.004, 0.005),
        shots=args.bb72_shots,
        base_seed=args.seed,
        include_relay_s5=True,
        n_stat_workers=args.workers,
        cnot_schedule=cnot_sched,
    )
    suite_b = _run_bb_suite(
        "gross_144",
        rounds=12,
        error_rates=(0.001, 0.002, 0.003, 0.004),
        shots=args.gross_shots,
        base_seed=args.seed + 10_000,
        include_relay_s5=not args.no_relay_s5_gross,
        n_stat_workers=args.workers,
        cnot_schedule=cnot_sched,
    )
    suite_c = _run_surface_suite(
        distances=(5, 7),
        error_rates=(0.003, 0.005),
        shots=args.surface_shots,
        base_seed=args.seed + 20_000,
        n_stat_workers=args.workers,
    )
    suite_d = _run_joint_xz_sanity_check(
        args.seed + 30_000, shots=args.xz_shots, cnot_schedule=cnot_sched
    )
    suite_e = _run_v12_ablation(
        args.seed + 40_000, shots=args.ablation_shots, cnot_schedule=cnot_sched
    )
    elapsed_s = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "mission": "pinforge_qec_sota_arena_v12",
        "version": "1.2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "ldpc": _pkg_version("ldpc"),
            "relay_bp": _pkg_version("relay-bp"),
            "numpy": np.__version__,
            "native_cpp": n_info,
        },
        "decoder_configs": {
            "pinforge_cavity_osd_v12": PINFORGE_V12_CONFIG,
            "ldpc_bp_osd7": LDPC_OSD7_CONFIG,
            "ldpc_bp_lsd0": LDPC_LSD0_CONFIG,
            "ibm_relay_bp_common": RELAY_BP_COMMON_CONFIG,
        },
        "methodology_and_latency_disclosure": (
            "All decoders in every cell receive the exact identical (H_circuit, prior_p, "
            "obs_matrix, detection_events, observable_flips) generated by unmodified Google "
            "Stim 1.16.0. BB qLDPC circuits use the exact verified depth-7 CNOT schedule "
            "with uniform circuit-level depolarizing noise on R/RX, M/MX, CX (DEPOLARIZE2), "
            "and idle qubits (DEPOLARIZE1). Suites A and B decode the exact CSS Z-check "
            "circuit DEM sector (Bravyi et al. Nature 2024 Z-memory decoding; preserves all "
            "hook, reset, measurement, and idle X-faults); Suite D verifies full coupled "
            "X+Z joint decoding (432 x 16,308). All 1-thread us/shot timings are measured "
            "strictly solo and uncontended on a deterministic prefix slice before spawning "
            "any worker pool. Worker pools parallelize ONLY remaining statistical shots for "
            "slow single-threaded baselines (bit-identical predictions). PinForge-CavityOSD "
            "v1.2 reports both solo 1-thread and full-batch 8-thread wall-clock us/shot."
        ),
        "suite_a_bb72_r6_circuit": suite_a,
        "suite_b_gross144_r12_circuit": suite_b,
        "suite_c_surface_code": suite_c,
        "suite_d_bb72_joint_xz_sanity": suite_d,
        "suite_e_v12_ablation": suite_e,
        "total_runtime_seconds": elapsed_s,
    }

    sealed = seal_ledger(payload, key_id="pinforge-qec-sota-v12")
    if not verify_ledger(sealed):
        raise RuntimeError("Sealed qec_sota_v12_results.json failed Ed25519/Merkle verification.")
    tampered = copy.deepcopy(sealed)
    tampered["version"] = "tampered"
    tamper_rep = verify_ledger_report(tampered)
    if tamper_rep["valid"]:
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
