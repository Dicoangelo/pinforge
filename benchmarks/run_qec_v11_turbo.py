"""PinForge v1.1.0 Turbo benchmark: Native C++17 QEC, Google Stim d=9, and IBM BB qLDPC Gross Codes.

Produces Ed25519 + RFC 6962 Merkle sealed `benchmarks/qec_v11_turbo_results.json` covering:
1. Native C++17 kernel metadata and exact bit-for-bit parity check vs v1.0.0 Numba.
2. Google Stim 1.16.0 surface_code:rotated_memory_x across d in {3, 5, 7, 9} x
   p in {0.002, 0.003, 0.005} (50,000 unseen shots for d=3,5,7; 20,000 for d=9;
   seed=20261223), comparing PyMatching 2.4.0 MWPM (1T C++), PyMatching 2.4.0
   CorrMWPM (1T C++), PinForge-Cavity C++17 Turbo (1T & 8T wall-clock us/shot,
   plus honest end-to-end latency with CorrMWPM fallback on non-converged shots),
   PinForge-Cavity C++17 Fast-Leg0 (1-leg speedup reference), and exact parity
   C++17 mode=0 speedup vs v1.0.0 Numba `benchmarks/stim_qec_results.json`.
   Computes exact error-suppression factors Lambda_{3->5}, Lambda_{5->7}, Lambda_{7->9}
   and paired exact two-sided McNemar p-values.
3. IBM Quantum Nature 2024 Bivariate Bicycle qLDPC codes [[72, 12, 6]] and
   [[144, 12, 12]] ("Gross Code"), algebraically verified over GF(2)
   (H_X H_Z^T = 0, exact ranks, k=12, symplectic L_X L_Z^T = I_12, PyMatching
   ValueError proof), across:
     - Code-capacity depolarizing noise: p in {0.01, 0.02, 0.03, 0.04, 0.05}, 10,000 shots/cell.
     - Phenomenological R=6 rounds with measurement errors: p in {0.003, 0.005, 0.007, 0.010},
       10,000 shots/cell.
   Comparing Uncorrected, Naive Undamped Min-Sum BP (C++17), and PinForge-Cavity C++17
   (Relay-BP + native bitpacked uint64_t GF(2) OSD-CS) in 1-thread and 8-thread latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import stim

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinforge.crypto import seal_ledger, verify_ledger  # noqa: E402
from pinforge.missions.qldpc_gross import (  # noqa: E402
    build_bb_code,
    evaluate_bb_code_cell,
    format_code_capacity_summary,
)
from pinforge.missions.stim_qec import (  # noqa: E402
    HAS_NUMBA,
    comparison_vs_baseline,
    compile_stim_dem,
    decode_pinforge_cavity,
    decode_pymatching_corr,
    decode_pymatching_mwpm,
    decoder_stats,
    warmup_numba_kernels,
)
from pinforge.native import (  # noqa: E402
    build_native,
    hybrid_corr_fastpath,
    native_info,
    relay_bp_batch,
)


def _cell_seed(base_seed: int, distance: int, p: float) -> int:
    return int(base_seed) + int(distance) * 100_003 + int(round(p * 1_000_000))


def _load_v10_numba_latencies() -> dict[tuple[int, float], float]:
    path = ROOT / "benchmarks" / "stim_qec_results.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[int, float], float] = {}
    for cell in data.get("cells", []):
        out[(int(cell["distance"]), float(cell["p"]))] = float(
            cell["pinforge_cavity_mwpm"]["latency_us_per_shot"]
        )
    return out


def _verify_numba_cpp_parity() -> dict[str, Any]:
    """Verify exact bit-for-bit prediction parity between C++17 mode=0 and Numba."""
    if not HAS_NUMBA:
        return {"verified": False, "reason": "numba_unavailable"}
    warmup_numba_kernels(3, 0.005)
    params = {
        "n_legs": 20,
        "leg0_iters": 20,
        "leg_iters": 16,
        "max_solutions": 3,
        "scale": 0.88,
        "damping": 0.20,
        "gamma_low": -0.30,
        "gamma_high": 0.75,
        "energy_gate": 999.0,
        "dirty_eps": 0.10,
        "llr_clip": 30.0,
    }
    checks: list[dict[str, Any]] = []
    for d, p, shots in ((3, 0.007, 5000), (5, 0.005, 2000)):
        dem = compile_stim_dem(d, p)
        dets, _ = dem.circuit.compile_detector_sampler(seed=42 + d).sample(
            shots, separate_observables=True
        )
        dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
        corr_p, _ = decode_pymatching_corr(dem, dets_u8)
        nb_p, nb_us, nb_meta = decode_pinforge_cavity(
            dem,
            dets_u8,
            mechanism_family="cavity_relay_corr",
            params=params,
            seed=1234,
            fallback_preds=corr_p,
            backend="numba",
        )
        cpp_p, cpp_us_8t, cpp_meta = decode_pinforge_cavity(
            dem,
            dets_u8,
            mechanism_family="cavity_relay_corr",
            params=params,
            seed=1234,
            fallback_preds=corr_p,
            backend="cpp",
            n_threads=8,
            turbo_fastpath=False,
        )
        _, cpp_us_1t, _ = decode_pinforge_cavity(
            dem,
            dets_u8[:1000],
            mechanism_family="cavity_relay_corr",
            params=params,
            seed=1234,
            fallback_preds=corr_p[:1000],
            backend="cpp",
            n_threads=1,
            turbo_fastpath=False,
        )
        diffs = int(np.sum(nb_p != cpp_p))
        rec = {
            "distance": d,
            "p": p,
            "shots": shots,
            "prediction_diffs": diffs,
            "exact_bit_parity": bool(diffs == 0),
            "numba_8t_us_per_shot": float(nb_us),
            "cpp17_mode0_8t_us_per_shot": float(cpp_us_8t),
            "cpp17_mode0_1t_us_per_shot": float(cpp_us_1t),
            "speedup_vs_numba_8t": float(nb_us / max(cpp_us_8t, 1e-9)),
            "numba_conv_rate": float(nb_meta["bp_convergence_rate"]),
            "cpp17_conv_rate": float(cpp_meta["bp_convergence_rate"]),
        }
        checks.append(rec)
        print(
            f"[parity] d={d} p={p:.3f} ({shots}) | diffs={diffs} | "
            f"Numba8T={nb_us:.2f}us | C++17_m0_8T={cpp_us_8t:.2f}us "
            f"({rec['speedup_vs_numba_8t']:.2f}x) | C++17_m0_1T={cpp_us_1t:.2f}us",
            flush=True,
        )
    all_ok = all(c["exact_bit_parity"] for c in checks)
    return {"verified": all_ok, "checks": checks}


def _decode_hybrid_timed(
    dem: Any,
    dets_u8: np.ndarray,
    *,
    cfg: dict[str, Any],
    seed: int,
    n_threads: int,
) -> tuple[np.ndarray, float, float, float, float]:
    """Run hybrid_corr_fastpath with CorrMWPM strictly on non-converged shots.

    Returns (preds, kernel_us_per_shot, fallback_us_per_shot, total_e2e_us_per_shot, conv_rate).
    """
    n_shots = int(len(dets_u8))
    t0 = time.perf_counter()
    preds_mask, conv_arr = hybrid_corr_fastpath(
        dets_u8,
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        fallback_mask=None,
        H_cols_bp=dem.H_cols_bp,
        fast_leg0_iters=int(cfg["fast_leg0_iters"]),
        n_legs=int(cfg["n_legs"]),
        leg_iters=int(cfg["leg_iters"]),
        max_solutions=int(cfg["max_solutions"]),
        scale=float(cfg["scale"]),
        damping=float(cfg["damping"]),
        gamma_low=float(cfg["gamma_low"]),
        gamma_high=float(cfg["gamma_high"]),
        energy_gate=float(cfg["energy_gate"]),
        dirty_eps=float(cfg["dirty_eps"]),
        llr_clip=float(cfg["llr_clip"]),
        use_osd_fallback=False,
        osd_cs_order=0,
        base_order=dem.base_order,
        seed=int(seed),
        n_threads=int(n_threads),
    )
    t1 = time.perf_counter()
    preds = (preds_mask & np.uint64(1)).astype(np.uint8)
    nc_idx = np.where(conv_arr == 0)[0]
    if len(nc_idx) > 0 and dem.matcher_corr is not None:
        preds[nc_idx] = dem.matcher_corr.decode_batch(
            dets_u8[nc_idx], enable_correlations=True
        )[:, 0].astype(np.uint8)
    t2 = time.perf_counter()
    kernel_us = (t1 - t0) * 1e6 / max(n_shots, 1)
    fb_us = (t2 - t1) * 1e6 / max(n_shots, 1)
    total_us = (t2 - t0) * 1e6 / max(n_shots, 1)
    return preds, float(kernel_us), float(fb_us), float(total_us), float(np.mean(conv_arr))


def _run_stim_v11_grid(
    *,
    test_seed: int = 20261223,
    shots_d357: int = 50_000,
    shots_d9: int = 20_000,
) -> dict[str, Any]:
    """Run Stim 1.16.0 d in {3,5,7,9} x p in {0.002,0.003,0.005} Turbo benchmark."""
    v10_lat = _load_v10_numba_latencies()
    distances = (3, 5, 7, 9)
    ps = (0.002, 0.003, 0.005)

    turbo_cfg = {
        "fast_leg0_iters": 8,
        "n_legs": 3,
        "leg_iters": 8,
        "max_solutions": 2,
        "scale": 0.88,
        "damping": 0.20,
        "gamma_low": -0.30,
        "gamma_high": 0.75,
        "energy_gate": 999.0,
        "dirty_eps": 0.15,
        "llr_clip": 30.0,
    }
    fast_l0_cfg = {
        **turbo_cfg,
        "n_legs": 1,
        "max_solutions": 1,
        "dirty_eps": 0.10,
    }

    cells: list[dict[str, Any]] = []
    agg_obs: list[np.ndarray] = []
    agg_mwpm: list[np.ndarray] = []
    agg_corr: list[np.ndarray] = []
    agg_pf: list[np.ndarray] = []

    for d in distances:
        n_shots = shots_d9 if d == 9 else shots_d357
        st_shots = min(n_shots, 2000 if d >= 7 else 5000)
        for p in ps:
            dem = compile_stim_dem(d, p)
            cseed = _cell_seed(test_seed, d, p)
            dets, obs = dem.circuit.compile_detector_sampler(seed=cseed).sample(
                n_shots, separate_observables=True
            )
            dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
            obs1 = np.ascontiguousarray(obs[:, 0], dtype=np.uint8)

            mwpm_p, mwpm_us = decode_pymatching_mwpm(dem, dets_u8)
            corr_p, corr_us = decode_pymatching_corr(dem, dets_u8)

            # Primary PinForge-Cavity C++17 Turbo (8-thread)
            pf_p, pf_k8_us, pf_fb8_us, pf_tot8_us, pf_conv = _decode_hybrid_timed(
                dem, dets_u8, cfg=turbo_cfg, seed=cseed, n_threads=8
            )
            # Apples-to-apples 1-thread latency slice
            _, pf_k1_us, pf_fb1_us, pf_tot1_us, _ = _decode_hybrid_timed(
                dem, dets_u8[:st_shots], cfg=turbo_cfg, seed=cseed, n_threads=1
            )

            # Fast-Leg0 (1-leg sparse active-cone + CorrMWPM fallback) speed reference
            l0_p, l0_k8_us, l0_fb8_us, l0_tot8_us, l0_conv = _decode_hybrid_timed(
                dem, dets_u8, cfg=fast_l0_cfg, seed=cseed, n_threads=8
            )
            _, l0_k1_us, _, l0_tot1_us, _ = _decode_hybrid_timed(
                dem, dets_u8[:st_shots], cfg=fast_l0_cfg, seed=cseed, n_threads=1
            )

            # Exact mode=0 parity kernel speed check (short slice for d<=7)
            m0_8t_us: float | None = None
            m0_1t_us: float | None = None
            if d <= 7:
                m0_n = min(n_shots, 1000 if d == 7 else 2000)
                t_m0 = time.perf_counter()
                relay_bp_batch(
                    dets_u8[:m0_n], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
                    dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
                    fallback_mask=corr_p[:m0_n].astype(np.uint64), H_cols_bp=dem.H_cols_bp,
                    n_legs=20, leg0_iters=20, leg_iters=16, max_solutions=3,
                    scale=0.88, damping=0.20, gamma_low=-0.30, gamma_high=0.75,
                    energy_gate=999.0, dirty_eps=0.10, llr_clip=30.0,
                    base_order=dem.base_order, seed=cseed, n_threads=8, mode=0,
                )
                m0_8t_us = float((time.perf_counter() - t_m0) * 1e6 / m0_n)
                m0_n1 = min(m0_n, 400 if d == 7 else 1000)
                t_m01 = time.perf_counter()
                relay_bp_batch(
                    dets_u8[:m0_n1], dem.n_det, dem.n_err, dem.prior_llr, dem.obs_mask,
                    dem.c_ptr, dem.c_idx, dem.edge_v, dem.v_cptr, dem.v_checks,
                    fallback_mask=corr_p[:m0_n1].astype(np.uint64), H_cols_bp=dem.H_cols_bp,
                    n_legs=20, leg0_iters=20, leg_iters=16, max_solutions=3,
                    scale=0.88, damping=0.20, gamma_low=-0.30, gamma_high=0.75,
                    energy_gate=999.0, dirty_eps=0.10, llr_clip=30.0,
                    base_order=dem.base_order, seed=cseed, n_threads=1, mode=0,
                )
                m0_1t_us = float((time.perf_counter() - t_m01) * 1e6 / m0_n1)

            vs_mwpm = comparison_vs_baseline(obs1, mwpm_p, pf_p)
            vs_corr = comparison_vs_baseline(obs1, corr_p, pf_p)
            l0_vs_mwpm = comparison_vs_baseline(obs1, mwpm_p, l0_p)
            l0_vs_corr = comparison_vs_baseline(obs1, corr_p, l0_p)

            v10_us = v10_lat.get((d, float(p)))
            spd_turbo = float(v10_us / pf_tot8_us) if v10_us is not None else None
            spd_l0 = float(v10_us / l0_tot8_us) if v10_us is not None else None
            spd_m0 = float(v10_us / m0_8t_us) if (v10_us is not None and m0_8t_us is not None) else None

            cell = {
                "distance": d,
                "rounds": d,
                "p": float(p),
                "shots": n_shots,
                "seed": cseed,
                "num_detectors": dem.n_det,
                "num_hypergraph_errors": dem.n_err,
                "degree_histogram": dem.degree_histogram,
                "hyperedge_3plus_fraction": dem.hyperedge_fraction,
                "pymatching_mwpm": decoder_stats(obs1, mwpm_p, mwpm_us),
                "pymatching_corr": decoder_stats(obs1, corr_p, corr_us),
                "pinforge_turbo_cpp": {
                    **decoder_stats(obs1, pf_p, pf_tot8_us),
                    "kernel_us_per_shot_8t": pf_k8_us,
                    "fallback_us_per_shot_8t": pf_fb8_us,
                    "latency_us_per_shot_1t": pf_tot1_us,
                    "kernel_us_per_shot_1t": pf_k1_us,
                    "fallback_us_per_shot_1t": pf_fb1_us,
                    "single_thread_shots": st_shots,
                    "bp_convergence_rate": pf_conv,
                    "fallback_fraction": float(1.0 - pf_conv),
                    "backend": "cpp17_hybrid_corr_fastpath",
                },
                "pinforge_fast_l0_cpp": {
                    **decoder_stats(obs1, l0_p, l0_tot8_us),
                    "kernel_us_per_shot_8t": l0_k8_us,
                    "fallback_us_per_shot_8t": l0_fb8_us,
                    "latency_us_per_shot_1t": l0_tot1_us,
                    "kernel_us_per_shot_1t": l0_k1_us,
                    "bp_convergence_rate": l0_conv,
                    "fallback_fraction": float(1.0 - l0_conv),
                    "vs_pymatching_mwpm": l0_vs_mwpm,
                    "vs_pymatching_corr": l0_vs_corr,
                },
                "exact_mode0_cpp_latency": {
                    "us_per_shot_8t": m0_8t_us,
                    "us_per_shot_1t": m0_1t_us,
                },
                "v10_numba_8t_us_per_shot": v10_us,
                "speedup_turbo_8t_vs_v10_numba": spd_turbo,
                "speedup_fast_l0_8t_vs_v10_numba": spd_l0,
                "speedup_exact_m0_8t_vs_v10_numba": spd_m0,
                "vs_pymatching_mwpm": vs_mwpm,
                "vs_pymatching_corr": vs_corr,
            }
            cells.append(cell)
            agg_obs.append(obs1)
            agg_mwpm.append(mwpm_p)
            agg_corr.append(corr_p)
            agg_pf.append(pf_p)

            spd_s = f"{spd_turbo:.1f}x" if spd_turbo is not None else "n/a"
            l0_s = f"{spd_l0:.1f}x" if spd_l0 is not None else "n/a"
            print(
                f"[stim] d={d} p={p:.3f} ({n_shots}) | "
                f"MWPM={cell['pymatching_mwpm']['ler']:.5f} ({mwpm_us:.2f}us) | "
                f"Corr={cell['pymatching_corr']['ler']:.5f} ({corr_us:.2f}us) | "
                f"Turbo={cell['pinforge_turbo_cpp']['ler']:.5f} "
                f"(8T={pf_tot8_us:.2f}us 1T={pf_tot1_us:.2f}us conv={pf_conv:.3f} vsNumba={spd_s}) | "
                f"FastL0={cell['pinforge_fast_l0_cpp']['ler']:.5f} "
                f"(8T={l0_tot8_us:.2f}us vsNumba={l0_s}) | "
                f"vsMWPM={vs_mwpm['rel_ler_reduction_pct']:+5.1f}% (p={vs_mwpm['mcnemar']['p_value']:.2e}) | "
                f"vsCorr={vs_corr['rel_ler_reduction_pct']:+5.1f}% (p={vs_corr['mcnemar']['p_value']:.2e})",
                flush=True,
            )

    # Error suppression factors Lambda_{3->5}, Lambda_{5->7}, Lambda_{7->9}
    lookup = {(c["distance"], c["p"]): c for c in cells}
    suppression_by_p: dict[str, Any] = {}
    for p in ps:
        entry: dict[str, Any] = {}
        for d_lo, d_hi in ((3, 5), (5, 7), (7, 9)):
            if (d_lo, p) in lookup and (d_hi, p) in lookup:
                c_lo, c_hi = lookup[(d_lo, p)], lookup[(d_hi, p)]
                ratios: dict[str, float | None] = {}
                for k in ("pymatching_mwpm", "pymatching_corr", "pinforge_turbo_cpp", "pinforge_fast_l0_cpp"):
                    lo_l = c_lo[k]["ler"]
                    hi_l = c_hi[k]["ler"]
                    ratios[k] = float(lo_l / hi_l) if hi_l > 0.0 else None
                entry[f"lambda_d{d_lo}_to_d{d_hi}"] = ratios
        suppression_by_p[f"{p:.3f}"] = entry

    all_obs = np.concatenate(agg_obs)
    all_mwpm = np.concatenate(agg_mwpm)
    all_corr = np.concatenate(agg_corr)
    all_pf = np.concatenate(agg_pf)

    turbo_spds = [
        c["speedup_turbo_8t_vs_v10_numba"]
        for c in cells
        if c["speedup_turbo_8t_vs_v10_numba"] is not None
    ]
    l0_spds = [
        c["speedup_fast_l0_8t_vs_v10_numba"]
        for c in cells
        if c["speedup_fast_l0_8t_vs_v10_numba"] is not None
    ]
    m0_spds = [
        c["speedup_exact_m0_8t_vs_v10_numba"]
        for c in cells
        if c["speedup_exact_m0_8t_vs_v10_numba"] is not None
    ]

    return {
        "benchmark_task": "surface_code:rotated_memory_x",
        "test_seed": test_seed,
        "distances": list(distances),
        "error_rates": list(ps),
        "turbo_config": turbo_cfg,
        "fast_l0_config": fast_l0_cfg,
        "summary": {
            "total_shots": int(len(all_obs)),
            "num_cells": len(cells),
            "wins_vs_pymatching_mwpm": sum(
                1 for c in cells if c["vs_pymatching_mwpm"]["rel_ler_reduction_pct"] > 0
            ),
            "wins_vs_pymatching_corr": sum(
                1 for c in cells if c["vs_pymatching_corr"]["rel_ler_reduction_pct"] > 0
            ),
            "ties_or_wins_vs_pymatching_corr": sum(
                1 for c in cells if c["vs_pymatching_corr"]["rel_ler_reduction_pct"] >= 0
            ),
            "pooled_mwpm_ler": float(np.mean(all_mwpm != all_obs)),
            "pooled_corr_ler": float(np.mean(all_corr != all_obs)),
            "pooled_turbo_ler": float(np.mean(all_pf != all_obs)),
            "pooled_vs_pymatching_mwpm": comparison_vs_baseline(all_obs, all_mwpm, all_pf),
            "pooled_vs_pymatching_corr": comparison_vs_baseline(all_obs, all_corr, all_pf),
            "turbo_speedup_range_vs_v10_numba": (
                [float(min(turbo_spds)), float(max(turbo_spds))] if turbo_spds else None
            ),
            "turbo_geomean_speedup_vs_v10_numba": (
                float(np.exp(np.mean(np.log(turbo_spds)))) if turbo_spds else None
            ),
            "fast_l0_speedup_range_vs_v10_numba": (
                [float(min(l0_spds)), float(max(l0_spds))] if l0_spds else None
            ),
            "fast_l0_geomean_speedup_vs_v10_numba": (
                float(np.exp(np.mean(np.log(l0_spds)))) if l0_spds else None
            ),
            "exact_m0_speedup_range_vs_v10_numba": (
                [float(min(m0_spds)), float(max(m0_spds))] if m0_spds else None
            ),
            "suppression_lambda": suppression_by_p,
        },
        "cells": cells,
    }


def _run_ibm_bb_qldpc_suite(
    *,
    shots: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Run IBM Nature 2024 [[72,12,6]] and [[144,12,12]] code-capacity and R=6 phenom sweeps."""
    cc_ps = (0.01, 0.02, 0.03, 0.04, 0.05)
    ph_ps = (0.003, 0.005, 0.007, 0.010)
    out: dict[str, Any] = {}

    for code_name in ("bb_72", "gross_144"):
        code = build_bb_code(code_name)
        cc_cells: list[dict[str, Any]] = []
        for p in cc_ps:
            # Deterministic code offset (avoids salted Python hash())
            code_off = 10_000 if code_name == "bb_72" else 20_000
            cseed = int(seed) + code_off + int(round(p * 1_000_000))
            cell = evaluate_bb_code_cell(
                code_name,
                p=p,
                shots=shots,
                noise_model="code_capacity",
                seed=cseed,
                measure_single_thread=True,
                single_thread_shots=min(shots, 2000),
                n_threads=8,
            )
            cc_cells.append(cell)
            u = cell["uncorrected"]
            nb = cell["naive_bp_cpp"]
            pf = cell["pinforge_cavity_cpp"]
            print(
                f"[qldpc CC] {code.label:14s} p={p:.2f} ({shots}) | "
                f"phys={u['analytical_physical_block_error_rate']:.4f} raw={u['block_error_rate']:.4f} | "
                f"NaiveBP={nb['block_error_rate']:.4f} "
                f"(conv={nb['bp_convergence_rate']:.3f}, 8T={nb['latency_us_per_shot']:.2f}us) | "
                f"PF={pf['block_error_rate']:.4f} perQ={pf['per_logical_qubit_error_rate']:.5f} "
                f"(conv={pf['bp_convergence_rate']:.4f}, osd={pf['osd_fallback_fraction']:.4f}, "
                f"8T={pf['latency_us_per_shot']:.2f}us, 1T={pf['latency_us_per_shot_1t']:.2f}us) | "
                f"vsNaive={cell['vs_naive_bp_cpp']['rel_ler_reduction_pct']:+5.1f}% "
                f"(p={cell['vs_naive_bp_cpp']['mcnemar']['p_value']:.2e})",
                flush=True,
            )

        ph_cells: list[dict[str, Any]] = []
        for p in ph_ps:
            code_off = 30_000 if code_name == "bb_72" else 40_000
            cseed = int(seed) + code_off + int(round(p * 1_000_000))
            cell = evaluate_bb_code_cell(
                code_name,
                p=p,
                shots=shots,
                noise_model="phenomenological",
                rounds=6,
                seed=cseed,
                measure_single_thread=True,
                single_thread_shots=min(shots, 1000),
                n_threads=8,
            )
            ph_cells.append(cell)
            u = cell["uncorrected"]
            nb = cell["naive_bp_cpp"]
            pf = cell["pinforge_cavity_cpp"]
            print(
                f"[qldpc PH] {code.label:14s} R=6 p={p:.3f} ({shots}) | "
                f"raw={u['block_error_rate']:.4f} | "
                f"NaiveBP={nb['block_error_rate']:.4f} "
                f"(conv={nb['bp_convergence_rate']:.3f}, 8T={nb['latency_us_per_shot']:.2f}us) | "
                f"PF={pf['block_error_rate']:.4f} perQ={pf['per_logical_qubit_error_rate']:.5f} "
                f"(conv={pf['bp_convergence_rate']:.4f}, osd={pf['osd_fallback_fraction']:.4f}, "
                f"8T={pf['latency_us_per_shot']:.2f}us, 1T={pf['latency_us_per_shot_1t']:.2f}us) | "
                f"vsNaive={cell['vs_naive_bp_cpp']['rel_ler_reduction_pct']:+5.1f}% "
                f"(p={cell['vs_naive_bp_cpp']['mcnemar']['p_value']:.2e})",
                flush=True,
            )

        out[code_name] = {
            "code_info": code.summary(),
            "code_capacity": {
                "noise_model": "depolarizing (I, X, Y, Z) with probs (1-p, p/3, p/3, p/3)",
                "error_rates": list(cc_ps),
                "shots_per_cell": shots,
                "summary": format_code_capacity_summary(cc_cells),
                "cells": cc_cells,
            },
            "phenomenological_r6": {
                "noise_model": "R=6 rounds depolarizing data (p) + measurement flip (p), ideal final readout",
                "rounds": 6,
                "error_rates": list(ph_ps),
                "shots_per_cell": shots,
                "summary": format_code_capacity_summary(ph_cells),
                "cells": ph_cells,
            },
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PinForge v1.1.0 Turbo QEC & IBM Gross Code benchmark.")
    parser.add_argument("--stim-shots", type=int, default=50_000)
    parser.add_argument("--d9-shots", type=int, default=20_000)
    parser.add_argument("--qldpc-shots", type=int, default=10_000)
    parser.add_argument("--stim-seed", type=int, default=20261223)
    parser.add_argument("--qldpc-seed", type=int, default=20261224)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "qec_v11_turbo_results.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if build_native(force=False) is None:
        raise RuntimeError("Failed to compile native C++17 cavity_core library.")
    n_info = native_info()
    print(f"[native] {n_info}", flush=True)

    parity = _verify_numba_cpp_parity()
    if HAS_NUMBA and not parity["verified"]:
        raise RuntimeError("Native C++17 mode=0 failed exact bit parity against Numba.")

    stim_res = _run_stim_v11_grid(
        test_seed=args.stim_seed,
        shots_d357=args.stim_shots,
        shots_d9=args.d9_shots,
    )
    qldpc_res = _run_ibm_bb_qldpc_suite(
        shots=args.qldpc_shots,
        seed=args.qldpc_seed,
    )
    elapsed_s = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "mission": "pinforge_mission_1_qec_v11_turbo",
        "version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "numpy": np.__version__,
            "has_numba": HAS_NUMBA,
            "native_cpp": n_info,
        },
        "latency_disclosure": (
            "PyMatching decode_batch uses single-thread C++ sparse blossom. "
            "PinForge-Cavity C++17 reports both 1-thread apples-to-apples latency "
            "(measured on a deterministic prefix slice) and 8-thread dynamic work-stealing "
            "wall-clock batch latency. For Stim surface codes, total_e2e_us includes "
            "PyMatching CorrMWPM fallback executed strictly on non-converged shots; "
            "kernel_us reports pure C++17 Relay-BP time. For IBM BB qLDPC codes, zero "
            "PyMatching code runs: 100% native C++17 Relay-BP + bitpacked uint64_t GF(2) OSD-CS."
        ),
        "numba_cpp_exact_parity": parity,
        "google_stim_v11_turbo": stim_res,
        "ibm_bb_qldpc": qldpc_res,
        "total_runtime_seconds": elapsed_s,
    }

    sealed = seal_ledger(payload, key_id="pinforge-qec-v11-turbo")
    if not verify_ledger(sealed):
        raise RuntimeError("Sealed qec_v11_turbo_results.json failed Ed25519/Merkle verification.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[sealed] {args.output} | runtime={elapsed_s:.1f}s | merkle_root={sealed['merkle_root']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
