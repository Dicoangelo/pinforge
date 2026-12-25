"""PinForge QEC v1.4 Journal-Grade Prestige Benchmark Suite.

Uncontended PRX Quantum / Quantum-caliber sweep reusing the exact verified
circuits, configurations, and decoder runners from `run_qec_v13_sota.py`
(zero per-cell tuning, fresh disjoint seeds `base_seed=20261401`).

Suites:
  1. 4-point sub-threshold log-log curve on 12-round IBM `[[144, 12, 12]]`
     Gross Code Z-sector (`936 x 8,784`, `28,944` nnz):
       - p = 0.002: 10,000 unseen shots
       - p = 0.003: 10,000 unseen shots
       - p = 0.004: 10,000 unseen shots
       - p = 0.005:  3,000 unseen shots (above-knee BP collapse stress test)
       All 6 decoders: `pinforge_v13_hq`, `pinforge_v13_fast`, `ldpc_bp_osd7`,
       `ldpc_bp_lsd0`, `ibm_relay_bp_s1`, `ibm_relay_bp_s5`.
  2. Full coupled `X+Z` 12-round `[[144, 12, 12]]` Gross Code
     (`1,728 x 67,608`, `369,360` nnz, 12 observables) in the non-zero
     failure regime:
       - p = 0.003: 1,000 unseen shots
       - p = 0.004: 1,000 unseen shots
       Decoders: `pinforge_v13_fast`, `pinforge_v13_hq`, `ibm_relay_bp_s1`,
       `ldpc_bp_lsd0`, plus a 5-shot solo 1T `ldpc_bp_osd7_probe` per cell.

Outputs Ed25519 + RFC 6962 Merkle sealed
`benchmarks/qec_v14_prestige_results.json` (`key_id="pinforge-qec-v14-prestige"`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Prevent hidden BLAS/OpenMP/Rayon oversubscription during solo 1T timing slices.
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import ldpc  # noqa: E402
import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import sinter  # noqa: E402
import stim  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_qec_v13_sota as v13  # noqa: E402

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
from pinforge.native import build_native, native_info  # noqa: E402

DEFAULT_SUITE1_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.002, 10000),
    (0.003, 10000),
    (0.004, 10000),
    (0.005, 3000),
)
DEFAULT_SUITE2_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.003, 1000),
    (0.004, 1000),
)
SUITE1_DECODERS: tuple[str, ...] = (
    "pinforge_v13_hq",
    "pinforge_v13_fast",
    "ldpc_bp_osd7",
    "ldpc_bp_lsd0",
    "ibm_relay_bp_s1",
    "ibm_relay_bp_s5",
)
SUITE2_DECODERS: tuple[str, ...] = (
    "pinforge_v13_fast",
    "pinforge_v13_hq",
    "ibm_relay_bp_s1",
    "ldpc_bp_lsd0",
)

# Forbidden prose artifacts inside the sealed JSON payload.
_AI_TELL_TERMS: tuple[str, ...] = (
    "delve",
    "tapestry",
    "testament",
    "game-changer",
    "game changer",
    "groundbreaking",
    "revolutionary",
    "cutting-edge",
    "leverage",
    "synergy",
    "unparalleled",
    "pivotal",
)


def clopper_pearson_ci_95(errors: int, total: int, alpha: float = 0.05) -> list[float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if total <= 0:
        return [0.0, 1.0]
    k = int(errors)
    n = int(total)
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [lo, hi]


def _block_stats_v14(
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
    out = v13._block_stats(
        true_mask,
        pred_mask,
        conv_arr,
        rounds=rounds,
        k_obs=k_obs,
        us_1t=us_1t,
        timed_shots=timed_shots,
        us_8t=us_8t,
        extra=extra,
    )
    out["clopper_pearson_95_ci"] = clopper_pearson_ci_95(out["errors"], out["shots"])
    return out


def fit_loglog_power_law(
    cells: list[dict[str, Any]],
    decoder_key: str,
    *,
    max_p: float | None = None,
) -> dict[str, Any]:
    """Weighted least-squares fit of log10(p_L) = a + slope_beta * log10(p).

    Uses delta-method inverse-variance weights on binomial counts:
      Var(log10(p_L)) = (1 - p_L) / (k * ln(10)^2)
      w_i = k_i * ln(10)^2 / (1 - p_{L,i})
    Points with errors == 0 (or errors == shots) are excluded cleanly.
    """
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    ps_used: list[float] = []
    errs_used: list[int] = []
    shots_used: list[int] = []
    ln10_sq = math.log(10.0) ** 2

    for cell in cells:
        p = float(cell["p"])
        if max_p is not None and p > max_p + 1e-12:
            continue
        dec = cell["decoders"][decoder_key]
        k = int(dec["errors"])
        n = int(dec["shots"])
        if k <= 0 or k >= n:
            continue
        p_l = k / n
        xs.append(math.log10(p))
        ys.append(math.log10(p_l))
        ws.append((k * ln10_sq) / max(1.0 - p_l, 1e-12))
        ps_used.append(p)
        errs_used.append(k)
        shots_used.append(n)

    m = len(xs)
    if m < 2:
        return {
            "status": "insufficient_nonzero_points",
            "n_points_used": m,
            "p_values_used": ps_used,
            "errors_used": errs_used,
            "shots_used": shots_used,
            "slope_beta": None,
            "implied_d_eff": None,
            "r_squared": None,
        }

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    w = np.asarray(ws, dtype=np.float64)
    w_sum = float(np.sum(w))
    x_bar = float(np.sum(w * x) / w_sum)
    y_bar = float(np.sum(w * y) / w_sum)
    dx = x - x_bar
    dy = y - y_bar
    s_xx = float(np.sum(w * dx * dx))
    s_xy = float(np.sum(w * dx * dy))
    s_yy = float(np.sum(w * dy * dy))

    if s_xx <= 0.0:
        return {
            "status": "degenerate_x",
            "n_points_used": m,
            "p_values_used": ps_used,
            "errors_used": errs_used,
            "shots_used": shots_used,
            "slope_beta": None,
            "implied_d_eff": None,
            "r_squared": None,
        }

    slope_beta = s_xy / s_xx
    intercept_a = y_bar - slope_beta * x_bar
    resid = y - (intercept_a + slope_beta * x)
    sse = float(np.sum(w * resid * resid))
    r_squared = float(1.0 - sse / s_yy) if s_yy > 0.0 else 1.0
    se_prop = math.sqrt(1.0 / s_xx)
    se_resid = math.sqrt((sse / (m - 2)) / s_xx) if m > 2 else None
    implied_d_eff = 2.0 * slope_beta

    return {
        "status": "ok",
        "model": "log10(p_L) = intercept_a + slope_beta * log10(p)",
        "weighting": "delta_method_inverse_variance: k * ln(10)^2 / (1 - p_L)",
        "d_eff_convention": "implied_d_eff = 2 * slope_beta",
        "n_points_used": m,
        "p_values_used": ps_used,
        "errors_used": errs_used,
        "shots_used": shots_used,
        "slope_beta": float(slope_beta),
        "slope_beta_se_propagated": float(se_prop),
        "slope_beta_se_residual": float(se_resid) if se_resid is not None else None,
        "intercept_a": float(intercept_a),
        "implied_d_eff": float(implied_d_eff),
        "implied_d_eff_se_propagated": float(2.0 * se_prop),
        "r_squared": r_squared,
        "weighted_sse": sse,
    }


def _check_json_hygiene(text: str) -> None:
    if "\u2014" in text:
        raise RuntimeError("Hygiene violation: em dash found in serialized JSON.")
    if "\u2013" in text:
        raise RuntimeError("Hygiene violation: en dash found in serialized JSON.")
    if "/Users/" in text:
        raise RuntimeError("Hygiene violation: hardcoded /Users/ path found in serialized JSON.")
    lower = text.lower()
    for term in _AI_TELL_TERMS:
        if term in lower:
            raise RuntimeError(f"Hygiene violation: forbidden term {term!r} found in JSON.")


def _run_suite1_gross_z(
    *,
    schedule: tuple[tuple[float, int], ...],
    base_seed: int,
    n_stat_workers: int,
    timing_scale: float = 1.0,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    verif = verify_bb_circuit_noiseless(
        "gross_144", rounds=12, schedule=cnot_schedule, noiseless_shots=1000
    )
    total_shots = sum(n for _, n in schedule)
    print(
        f"\n=== Suite 1: [[144,12,12]] R=12 Z-sector (4-point, {total_shots} total shots) | "
        f"noiseless_flips={verif['noiseless_detector_flips']}/{verif['noiseless_observable_flips']} ===",
        flush=True,
    )

    cells: list[dict[str, Any]] = []
    agg_true_all: list[np.ndarray] = []
    agg_preds_all: dict[str, list[np.ndarray]] = {k: [] for k in SUITE1_DECODERS}
    agg_true_sub: list[np.ndarray] = []
    agg_preds_sub: dict[str, list[np.ndarray]] = {k: [] for k in SUITE1_DECODERS}

    for p, shots in schedule:
        t_cell = time.perf_counter()
        dem = compile_bb_circuit_dem(
            "gross_144", p, rounds=12, sector="Z", schedule=cnot_schedule, verify_noiseless=False
        )
        cseed = v13._cell_seed(base_seed, 14412, p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_z = np.ascontiguousarray(dets_all[:, dem.detector_indices], dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        if p <= 0.003:
            t_pf = max(1, min(shots, int(round(200 * timing_scale))))
            t_osd = max(1, min(shots, int(round(40 * timing_scale))))
            t_lsd = max(1, min(shots, int(round(60 * timing_scale))))
            t_rb = max(1, min(shots, int(round(100 * timing_scale))))
        else:
            t_pf = max(1, min(shots, int(round(100 * timing_scale))))
            t_osd = max(1, min(shots, int(round(25 * timing_scale))))
            t_lsd = max(1, min(shots, int(round(50 * timing_scale))))
            t_rb = max(1, min(shots, int(round(60 * timing_scale))))

        print(
            f"\n--- [S1 p={p:.3f} n={shots} seed={cseed} {dem.n_det}x{dem.n_err} nnz={dem.H_csc.nnz}] ---",
            flush=True,
        )

        t0 = time.perf_counter()
        pfh_m, pfh_st, pfh_1t, pfh_8t, pfh_diag = v13._run_pinforge_variant(
            dem, dets_z, v13.PFV13_HQ_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-HQ   done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pfh_1t:.0f}us 8T={pfh_8t:.0f}us)",
            flush=True,
        )

        t0 = time.perf_counter()
        pff_m, pff_st, pff_1t, pff_8t, pff_diag = v13._run_pinforge_variant(
            dem, dets_z, v13.PFV13_FAST_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-Fast done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pff_1t:.0f}us 8T={pff_8t:.0f}us)",
            flush=True,
        )

        t0 = time.perf_counter()
        osd_m, osd_c, osd_1t, osd_tn = v13._run_external_decoder(
            "ldpc_osd7",
            v13.LDPC_OSD7_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_osd,
            n_stat_workers=n_stat_workers,
        )
        print(f"  OSD7    done in {time.perf_counter() - t0:6.1f}s (1T={osd_1t:.0f}us)", flush=True)

        t0 = time.perf_counter()
        lsd_m, lsd_c, lsd_1t, lsd_tn = v13._run_external_decoder(
            "ldpc_lsd0",
            v13.LDPC_LSD0_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_lsd,
            n_stat_workers=n_stat_workers,
        )
        print(f"  LSD0    done in {time.perf_counter() - t0:6.1f}s (1T={lsd_1t:.0f}us)", flush=True)

        t0 = time.perf_counter()
        rb1_m, rb1_c, rb1_1t, rb1_tn = v13._run_external_decoder(
            "relay_bp",
            {**v13.RELAY_BP_COMMON_CONFIG, "stop_nconv": 1},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_rb,
            n_stat_workers=n_stat_workers,
        )
        print(f"  RB1     done in {time.perf_counter() - t0:6.1f}s (1T={rb1_1t:.0f}us)", flush=True)

        t0 = time.perf_counter()
        rb5_m, rb5_c, rb5_1t, rb5_tn = v13._run_external_decoder(
            "relay_bp",
            {**v13.RELAY_BP_COMMON_CONFIG, "stop_nconv": 5},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_z,
            timing_shots=t_rb,
            n_stat_workers=n_stat_workers,
        )
        print(f"  RB5     done in {time.perf_counter() - t0:6.1f}s (1T={rb5_1t:.0f}us)", flush=True)

        dec_entries = {
            "pinforge_v13_hq": _block_stats_v14(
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
            "pinforge_v13_fast": _block_stats_v14(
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
            "ldpc_bp_osd7": _block_stats_v14(
                true_m, osd_m, osd_c, rounds=12, k_obs=12, us_1t=osd_1t, timed_shots=osd_tn
            ),
            "ldpc_bp_lsd0": _block_stats_v14(
                true_m, lsd_m, lsd_c, rounds=12, k_obs=12, us_1t=lsd_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats_v14(
                true_m, rb1_m, rb1_c, rounds=12, k_obs=12, us_1t=rb1_1t, timed_shots=rb1_tn
            ),
            "ibm_relay_bp_s5": _block_stats_v14(
                true_m, rb5_m, rb5_c, rounds=12, k_obs=12, us_1t=rb5_1t, timed_shots=rb5_tn
            ),
        }

        speedups_1t = {
            "hq_vs_osd7": float(osd_1t / max(pfh_1t, 1e-9)),
            "hq_vs_lsd0": float(lsd_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb5": float(rb5_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb1": float(rb1_1t / max(pfh_1t, 1e-9)),
            "fast_vs_osd7": float(osd_1t / max(pff_1t, 1e-9)),
            "fast_vs_lsd0": float(lsd_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb5": float(rb5_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb1": float(rb1_1t / max(pff_1t, 1e-9)),
            "fast_vs_hq": float(pfh_1t / max(pff_1t, 1e-9)),
        }
        mcnemar_hq = {
            "vs_ldpc_bp_osd7": v13._compare_block(true_m, osd_m, pfh_m),
            "vs_ldpc_bp_lsd0": v13._compare_block(true_m, lsd_m, pfh_m),
            "vs_ibm_relay_bp_s1": v13._compare_block(true_m, rb1_m, pfh_m),
            "vs_ibm_relay_bp_s5": v13._compare_block(true_m, rb5_m, pfh_m),
            "vs_pinforge_v13_fast": v13._compare_block(true_m, pff_m, pfh_m),
        }
        mcnemar_fast = {
            "vs_ldpc_bp_osd7": v13._compare_block(true_m, osd_m, pff_m),
            "vs_ldpc_bp_lsd0": v13._compare_block(true_m, lsd_m, pff_m),
            "vs_ibm_relay_bp_s1": v13._compare_block(true_m, rb1_m, pff_m),
            "vs_ibm_relay_bp_s5": v13._compare_block(true_m, rb5_m, pff_m),
        }

        preds_map = {
            "pinforge_v13_hq": pfh_m,
            "pinforge_v13_fast": pff_m,
            "ldpc_bp_osd7": osd_m,
            "ldpc_bp_lsd0": lsd_m,
            "ibm_relay_bp_s1": rb1_m,
            "ibm_relay_bp_s5": rb5_m,
        }
        agg_true_all.append(true_m)
        for k in SUITE1_DECODERS:
            agg_preds_all[k].append(preds_map[k])
        if p <= 0.004 + 1e-12:
            agg_true_sub.append(true_m)
            for k in SUITE1_DECODERS:
                agg_preds_sub[k].append(preds_map[k])

        cell_s = float(time.perf_counter() - t_cell)
        cells.append(
            {
                "code": "gross_144",
                "rounds": 12,
                "sector": "Z",
                "p": float(p),
                "regime": "sub_threshold" if p <= 0.004 + 1e-12 else "above_knee_stress",
                "shots": int(shots),
                "seed": cseed,
                "n_det": int(dem.n_det),
                "n_err": int(dem.n_err),
                "nnz": int(dem.H_csc.nnz),
                "avg_detector_weight": float(dets_z.sum(axis=1).mean()),
                "cell_runtime_seconds": cell_s,
                "decoders": dec_entries,
                "speedups_1t": speedups_1t,
                "pairwise_mcnemar_hq": mcnemar_hq,
                "pairwise_mcnemar_fast": mcnemar_fast,
            }
        )
        print(
            f"[S1 p={p:.3f} n={shots} {cell_s:.1f}s] "
            f"HQ={dec_entries['pinforge_v13_hq']['errors']}/{shots} ({pfh_1t:.0f}us) | "
            f"Fast={dec_entries['pinforge_v13_fast']['errors']}/{shots} ({pff_1t:.0f}us) | "
            f"OSD7={dec_entries['ldpc_bp_osd7']['errors']}/{shots} ({osd_1t:.0f}us) | "
            f"LSD0={dec_entries['ldpc_bp_lsd0']['errors']}/{shots} ({lsd_1t:.0f}us) | "
            f"RB1={dec_entries['ibm_relay_bp_s1']['errors']}/{shots} ({rb1_1t:.0f}us) | "
            f"RB5={dec_entries['ibm_relay_bp_s5']['errors']}/{shots} ({rb5_1t:.0f}us)",
            flush=True,
        )

    sub_fits = {k: fit_loglog_power_law(cells, k, max_p=0.004) for k in SUITE1_DECODERS}
    all_fits = {k: fit_loglog_power_law(cells, k, max_p=None) for k in SUITE1_DECODERS}

    all_t = np.concatenate(agg_true_all)
    pfh_all = np.concatenate(agg_preds_all["pinforge_v13_hq"])
    pff_all = np.concatenate(agg_preds_all["pinforge_v13_fast"])

    sub_t = np.concatenate(agg_true_sub) if agg_true_sub else np.array([], dtype=np.uint64)
    pfh_sub = np.concatenate(agg_preds_sub["pinforge_v13_hq"]) if agg_true_sub else sub_t
    pff_sub = np.concatenate(agg_preds_sub["pinforge_v13_fast"]) if agg_true_sub else sub_t

    return {
        "code": "gross_144",
        "rounds": 12,
        "sector": "Z",
        "circuit_verification": verif,
        "schedule": [{"p": float(p), "shots": int(n)} for p, n in schedule],
        "error_rates": [float(p) for p, _ in schedule],
        "total_shots": int(len(all_t)),
        "sub_threshold_total_shots": int(len(sub_t)),
        "loglog_power_law_fits_sub_threshold": sub_fits,
        "loglog_power_law_fits_all_points": all_fits,
        "pooled_mcnemar_sub_threshold_hq": (
            {
                f"vs_{k}": v13._compare_block(sub_t, np.concatenate(v), pfh_sub)
                for k, v in agg_preds_sub.items()
                if k != "pinforge_v13_hq"
            }
            if len(sub_t) > 0
            else {}
        ),
        "pooled_mcnemar_sub_threshold_fast": (
            {
                f"vs_{k}": v13._compare_block(sub_t, np.concatenate(v), pff_sub)
                for k, v in agg_preds_sub.items()
                if k not in ("pinforge_v13_fast", "pinforge_v13_hq")
            }
            if len(sub_t) > 0
            else {}
        ),
        "pooled_mcnemar_all_hq": {
            f"vs_{k}": v13._compare_block(all_t, np.concatenate(v), pfh_all)
            for k, v in agg_preds_all.items()
            if k != "pinforge_v13_hq"
        },
        "pooled_mcnemar_all_fast": {
            f"vs_{k}": v13._compare_block(all_t, np.concatenate(v), pff_all)
            for k, v in agg_preds_all.items()
            if k not in ("pinforge_v13_fast", "pinforge_v13_hq")
        },
        "cells": cells,
    }


def _run_suite2_gross_xz(
    *,
    schedule: tuple[tuple[float, int], ...],
    base_seed: int,
    n_stat_workers: int,
    osd7_probe_shots: int = 5,
    timing_scale: float = 1.0,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    total_shots = sum(n for _, n in schedule)
    print(
        f"\n=== Suite 2: Full Coupled X+Z Gross Code 1,728 x 67,608 ({total_shots} total shots) ===",
        flush=True,
    )
    cells: list[dict[str, Any]] = []
    agg_true: list[np.ndarray] = []
    agg_preds: dict[str, list[np.ndarray]] = {k: [] for k in SUITE2_DECODERS}

    for p, shots in schedule:
        t_cell = time.perf_counter()
        t_dem = time.perf_counter()
        dem = compile_bb_circuit_dem(
            "gross_144", p, rounds=12, sector="XZ", schedule=cnot_schedule, verify_noiseless=False
        )
        dem_s = float(time.perf_counter() - t_dem)
        cseed = v13._cell_seed(base_seed, 14499, p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_xz = np.ascontiguousarray(dets_all, dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        t_pf = max(1, min(shots, int(round(25 * timing_scale))))
        t_rb1 = max(1, min(shots, int(round(20 * timing_scale))))
        t_lsd = max(1, min(shots, int(round(10 * timing_scale))))

        print(
            f"\n--- [S2 XZ p={p:.3f} n={shots} seed={cseed} {dem.n_det}x{dem.n_err} "
            f"nnz={dem.H_csc.nnz} dem={dem_s:.1f}s] ---",
            flush=True,
        )

        t0 = time.perf_counter()
        pff_m, pff_st, pff_1t, pff_8t, pff_diag = v13._run_pinforge_variant(
            dem, dets_xz, v13.PFV13_FAST_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-Fast done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pff_1t:.0f}us 8T={pff_8t:.0f}us)",
            flush=True,
        )

        t0 = time.perf_counter()
        pfh_m, pfh_st, pfh_1t, pfh_8t, pfh_diag = v13._run_pinforge_variant(
            dem, dets_xz, v13.PFV13_HQ_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-HQ   done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pfh_1t:.0f}us 8T={pfh_8t:.0f}us)",
            flush=True,
        )

        t0 = time.perf_counter()
        rb1_m, rb1_c, rb1_1t, rb1_tn = v13._run_external_decoder(
            "relay_bp",
            {**v13.RELAY_BP_COMMON_CONFIG, "stop_nconv": 1},
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_xz,
            timing_shots=t_rb1,
            n_stat_workers=n_stat_workers,
        )
        print(f"  RB1     done in {time.perf_counter() - t0:6.1f}s (1T={rb1_1t:.0f}us)", flush=True)

        t0 = time.perf_counter()
        lsd_m, lsd_c, lsd_1t, lsd_tn = v13._run_external_decoder(
            "ldpc_lsd0",
            v13.LDPC_LSD0_CONFIG,
            dem.H_csc,
            dem.probs,
            dem.obs_matrix,
            dets_xz,
            timing_shots=t_lsd,
            n_stat_workers=n_stat_workers,
        )
        print(f"  LSD0    done in {time.perf_counter() - t0:6.1f}s (1T={lsd_1t:.0f}us)", flush=True)

        # Solo 1T timing probe for global BP+OSD-7 on 67,608 columns.
        n_probe = min(shots, int(osd7_probe_shots))
        osd_dec = ldpc.BpOsdDecoder(dem.H_csc, error_channel=list(dem.probs), **v13.LDPC_OSD7_CONFIG)
        osd_errs = 0
        osd_convs = 0
        t_osd0 = time.perf_counter()
        for idx in range(n_probe):
            ev = osd_dec.decode(dets_xz[idx])
            osd_convs += int(osd_dec.converge)
            if np.any(((dem.obs_matrix @ ev) & 1) != obs_all[idx]):
                osd_errs += 1
        osd_1t = float((time.perf_counter() - t_osd0) * 1e6 / max(n_probe, 1))
        print(
            f"  OSD7p   done in {time.perf_counter() - t_osd0:6.1f}s "
            f"({osd_errs}/{n_probe}, 1T={osd_1t:.0f}us)",
            flush=True,
        )

        dec_entries = {
            "ldpc_bp_osd7_probe": {
                "errors": int(osd_errs),
                "shots": int(n_probe),
                "block_error_rate": float(osd_errs / max(n_probe, 1)),
                "clopper_pearson_95_ci": clopper_pearson_ci_95(osd_errs, n_probe),
                "bp_convergence_rate": float(osd_convs / max(n_probe, 1)),
                "exact_syndrome_rate": float(osd_convs / max(n_probe, 1)),
                "latency_us_per_shot_1t": osd_1t,
                "timed_shots_1t": int(n_probe),
            },
            "ldpc_bp_lsd0": _block_stats_v14(
                true_m, lsd_m, lsd_c, rounds=12, k_obs=12, us_1t=lsd_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": _block_stats_v14(
                true_m, rb1_m, rb1_c, rounds=12, k_obs=12, us_1t=rb1_1t, timed_shots=rb1_tn
            ),
            "pinforge_v13_fast": _block_stats_v14(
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
            "pinforge_v13_hq": _block_stats_v14(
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

        preds_map = {
            "pinforge_v13_fast": pff_m,
            "pinforge_v13_hq": pfh_m,
            "ibm_relay_bp_s1": rb1_m,
            "ldpc_bp_lsd0": lsd_m,
        }
        agg_true.append(true_m)
        for k in SUITE2_DECODERS:
            agg_preds[k].append(preds_map[k])

        cell_s = float(time.perf_counter() - t_cell)
        cells.append(
            {
                "code": "gross_144",
                "rounds": 12,
                "sector": "XZ_joint",
                "p": float(p),
                "shots": int(shots),
                "seed": cseed,
                "dem_compile_seconds": dem_s,
                "cell_runtime_seconds": cell_s,
                "n_det": int(dem.n_det),
                "n_err": int(dem.n_err),
                "nnz": int(dem.H_csc.nnz),
                "n_obs": int(dem.n_obs),
                "avg_detector_weight": float(dets_xz.sum(axis=1).mean()),
                "h_cols_bp_bytes": int(dem.H_cols_bp.nbytes),
                "decoders": dec_entries,
                "speedups_1t": {
                    "hq_vs_osd7_probe": float(osd_1t / max(pfh_1t, 1e-9)),
                    "hq_vs_lsd0": float(lsd_1t / max(pfh_1t, 1e-9)),
                    "hq_vs_rb1": float(rb1_1t / max(pfh_1t, 1e-9)),
                    "fast_vs_osd7_probe": float(osd_1t / max(pff_1t, 1e-9)),
                    "fast_vs_lsd0": float(lsd_1t / max(pff_1t, 1e-9)),
                    "fast_vs_rb1": float(rb1_1t / max(pff_1t, 1e-9)),
                    "fast_vs_hq": float(pfh_1t / max(pff_1t, 1e-9)),
                },
                "speedups_8t_vs_baseline_1t": {
                    "hq_8t_vs_osd7_probe_1t": float(osd_1t / max(pfh_8t, 1e-9)),
                    "hq_8t_vs_lsd0_1t": float(lsd_1t / max(pfh_8t, 1e-9)),
                    "hq_8t_vs_rb1_1t": float(rb1_1t / max(pfh_8t, 1e-9)),
                    "fast_8t_vs_osd7_probe_1t": float(osd_1t / max(pff_8t, 1e-9)),
                    "fast_8t_vs_lsd0_1t": float(lsd_1t / max(pff_8t, 1e-9)),
                    "fast_8t_vs_rb1_1t": float(rb1_1t / max(pff_8t, 1e-9)),
                },
                "pairwise_mcnemar_hq": {
                    "vs_ldpc_bp_lsd0": v13._compare_block(true_m, lsd_m, pfh_m),
                    "vs_ibm_relay_bp_s1": v13._compare_block(true_m, rb1_m, pfh_m),
                    "vs_pinforge_v13_fast": v13._compare_block(true_m, pff_m, pfh_m),
                },
                "pairwise_mcnemar_fast": {
                    "vs_ldpc_bp_lsd0": v13._compare_block(true_m, lsd_m, pff_m),
                    "vs_ibm_relay_bp_s1": v13._compare_block(true_m, rb1_m, pff_m),
                },
            }
        )
        print(
            f"[S2 XZ p={p:.3f} n={shots} {cell_s:.1f}s] "
            f"PF-HQ={dec_entries['pinforge_v13_hq']['errors']}/{shots} "
            f"(1T={pfh_1t:.0f}us 8T={pfh_8t:.0f}us) | "
            f"PF-Fast={dec_entries['pinforge_v13_fast']['errors']}/{shots} "
            f"(1T={pff_1t:.0f}us 8T={pff_8t:.0f}us) | "
            f"RB1={dec_entries['ibm_relay_bp_s1']['errors']}/{shots} ({rb1_1t:.0f}us) | "
            f"LSD0={dec_entries['ldpc_bp_lsd0']['errors']}/{shots} ({lsd_1t:.0f}us) | "
            f"OSD7p({n_probe})={osd_errs}/{n_probe} ({osd_1t:.0f}us)",
            flush=True,
        )

    all_t = np.concatenate(agg_true)
    pfh_all = np.concatenate(agg_preds["pinforge_v13_hq"])
    pff_all = np.concatenate(agg_preds["pinforge_v13_fast"])
    return {
        "code": "gross_144",
        "rounds": 12,
        "sector": "XZ_joint",
        "schedule": [{"p": float(p), "shots": int(n)} for p, n in schedule],
        "error_rates": [float(p) for p, _ in schedule],
        "total_shots": int(len(all_t)),
        "pooled_mcnemar_hq": {
            f"vs_{k}": v13._compare_block(all_t, np.concatenate(v), pfh_all)
            for k, v in agg_preds.items()
            if k != "pinforge_v13_hq"
        },
        "pooled_mcnemar_fast": {
            f"vs_{k}": v13._compare_block(all_t, np.concatenate(v), pff_all)
            for k, v in agg_preds.items()
            if k not in ("pinforge_v13_fast", "pinforge_v13_hq")
        },
        "cells": cells,
    }


def _parse_schedule(spec: str) -> tuple[tuple[float, int], ...]:
    items: list[tuple[float, int]] = []
    for part in spec.split(","):
        p_s, n_s = part.strip().split(":")
        items.append((float(p_s), int(n_s)))
    return tuple(items)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PinForge QEC v1.4 journal-grade prestige benchmark suite."
    )
    parser.add_argument("--base-seed", type=int, default=20261401)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--osd7-probe-shots", type=int, default=5)
    parser.add_argument("--suite1-schedule", type=str, default=None)
    parser.add_argument("--suite2-schedule", type=str, default=None)
    parser.add_argument("--timing-scale", type=float, default=1.0)
    parser.add_argument(
        "--schedule",
        choices=tuple(DEPTH7_SCHEDULES.keys()),
        default="legacy-v15",
        help="Depth-7 BB CNOT schedule (default: legacy-v15 for exact Receipt #10 reproduction).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BENCH_DIR / "qec_v14_prestige_results.json",
    )
    args = parser.parse_args()
    _, cnot_sched = resolve_depth7_schedule(args.schedule)

    s1_sched = _parse_schedule(args.suite1_schedule) if args.suite1_schedule else DEFAULT_SUITE1_SCHEDULE
    s2_sched = _parse_schedule(args.suite2_schedule) if args.suite2_schedule else DEFAULT_SUITE2_SCHEDULE

    t_start = time.perf_counter()
    if build_native(force=False) is None:
        raise RuntimeError("Failed to compile native C++17 cavity_core library.")
    n_info = native_info()
    print(f"[native] {n_info}", flush=True)
    print(f"[config] base_seed={args.base_seed} workers={args.workers}", flush=True)
    print(f"[config] suite1={s1_sched}", flush=True)
    print(f"[config] suite2={s2_sched}", flush=True)

    suite1 = _run_suite1_gross_z(
        schedule=s1_sched,
        base_seed=args.base_seed,
        n_stat_workers=args.workers,
        timing_scale=args.timing_scale,
        cnot_schedule=cnot_sched,
    )
    suite2 = _run_suite2_gross_xz(
        schedule=s2_sched,
        base_seed=args.base_seed + 50_000,
        n_stat_workers=args.workers,
        osd7_probe_shots=args.osd7_probe_shots,
        timing_scale=args.timing_scale,
        cnot_schedule=cnot_sched,
    )
    elapsed_s = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "mission": "pinforge_qec_v14_prestige",
        "version": "1.4.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_seed": int(args.base_seed),
        "software": {
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "sinter": sinter.__version__,
            "ldpc": v13._pkg_version("ldpc"),
            "relay_bp": v13._pkg_version("relay-bp"),
            "numpy": np.__version__,
            "native_cpp": n_info,
        },
        "decoder_configs": {
            "pinforge_v13_fast": v13.PFV13_FAST_CONFIG,
            "pinforge_v13_hq": v13.PFV13_HQ_CONFIG,
            "ldpc_bp_osd7": v13.LDPC_OSD7_CONFIG,
            "ldpc_bp_lsd0": v13.LDPC_LSD0_CONFIG,
            "ibm_relay_bp_common": v13.RELAY_BP_COMMON_CONFIG,
        },
        "methodology_and_latency_disclosure": (
            "All decoders in every benchmark cell evaluate the exact identical "
            "(H_circuit, prior_p, obs_matrix, detection_events, observable_flips) "
            "generated by unmodified Google Stim 1.16.0 with fresh disjoint seeds "
            f"(base_seed={int(args.base_seed)}, zero overlap with v1.3 base_seed=20261301). "
            "BB qLDPC circuits use the verified depth-7 CNOT syndrome-extraction schedule "
            "with uniform circuit-level depolarizing noise on resets, measurements, CX gates, "
            "and idle qubits. Zero per-cell tuning is applied; all decoder presets are identical "
            "to v1.3. Suite 1 spans 4 noise rates on the 12-round [[144,12,12]] Gross Code "
            "Z-sector DEM (936 x 8,784, 28,944 nnz): p=0.002/0.003/0.004 at 10,000 unseen shots "
            "each and p=0.005 at 3,000 unseen shots as an above-knee BP collapse stress test "
            "(33,000 total unseen shots). Suite 2 evaluates the full coupled X+Z 12-round "
            "[[144,12,12]] Gross Code DEM (1,728 x 67,608, 369,360 nnz, 12 logical observables) "
            "at p=0.003 and p=0.004 with 1,000 unseen shots each (2,000 total unseen shots) plus "
            "a 5-shot solo 1-thread global BP+OSD-7 timing probe per cell. Both exact Wilson 95% "
            "and exact Clopper-Pearson 95% binomial CIs are reported alongside exact paired "
            "McNemar tests and delta-method weighted least-squares log-log power-law fits "
            "(reporting both slope_beta and implied_d_eff = 2 * slope_beta). All 1-thread "
            "us/shot timings are measured solo and uncontended on a deterministic prefix slice "
            "before launching any 8-worker parallel pool; parallel pools accelerate only "
            "remaining statistical shots."
        ),
        "suite_1_gross144_r12_z_loglog": suite1,
        "suite_2_gross144_r12_joint_xz_nonzero": suite2,
        "total_runtime_seconds": elapsed_s,
    }

    sealed = seal_ledger(payload, key_id="pinforge-qec-v14-prestige")
    if not verify_ledger(sealed):
        raise RuntimeError("Sealed qec_v14_prestige_results.json failed Ed25519/Merkle verification.")
    tampered = copy.deepcopy(sealed)
    tampered["version"] = "tampered"
    if verify_ledger_report(tampered)["valid"]:
        raise RuntimeError("Tamper check unexpectedly passed!")

    out_text = json.dumps(sealed, indent=2) + "\n"
    _check_json_hygiene(out_text)

    # Confirm 1-byte raw JSON tamper fails when parsed back.
    reparsed = json.loads(out_text)
    if not verify_ledger(reparsed):
        raise RuntimeError("Reparsed JSON failed Ed25519/Merkle verification.")
    reparsed_tamper = copy.deepcopy(reparsed)
    reparsed_tamper["total_runtime_seconds"] = float(reparsed_tamper["total_runtime_seconds"]) + 1.0
    if verify_ledger_report(reparsed_tamper)["valid"]:
        raise RuntimeError("1-field tamper check on reparsed JSON unexpectedly passed!")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(out_text, encoding="utf-8")
    print(
        f"\n[sealed] {args.output} | runtime={elapsed_s:.1f}s | "
        f"merkle_root={sealed['merkle_root']} | tamper_rejected=True",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
