"""Standalone verification benchmark for PinForge Mission #1 (Google Stim QEC).

Runs:
1. Validation hyperparameter evolution (`PinForgeCompiler`-compatible,
   `20,000` shots/cell, `seed=1001`) strictly separated from the test set.
2. Strictly unseen held-out test benchmark: `100,000` shots per `(d, p)` cell
   (`seed=20261222`) across `d in {3, 5, 7}` x `p in {0.002, 0.003, 0.005, 0.007}`
   (`1,200,000` total unmodified Google Stim circuit-level shots!) comparing:
     - Official Google `PyMatching 2.4.0` MWPM (`enable_correlations=False`)
     - Google `PyMatching 2.4.0` Correlated MWPM (`enable_correlations=True`)
     - Standard Undamped Min-Sum `Naive-BP-MWPM` (`damping=0, scale=1, iters=10`)
     - Evolved `PinForge-CavityMWPM` (disordered-memory Relay-BP + CorrMWPM)
3. Generalization sanity checks on `surface_code:rotated_memory_z` (`d=5, p=0.005`)
   and non-decomposable `color_code:memory_xyz` (`d=5, p=0.003`).
4. Cryptographically seals `benchmarks/stim_qec_results.json` with Ed25519 +
   RFC 6962 Merkle root via `pinforge.crypto.seal_ledger`.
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
from pinforge.missions.stim_qec import (  # noqa: E402
    HAS_NUMBA,
    comparison_vs_baseline,
    compile_stim_dem,
    decode_naive_bp_mwpm,
    decode_pinforge_cavity,
    decode_pymatching_corr,
    decode_pymatching_mwpm,
    decoder_stats,
    warmup_numba_kernels,
)


def _cell_seed(base_seed: int, distance: int, p: float) -> int:
    return int(base_seed) + int(distance) * 100_003 + int(round(p * 1_000_000))


def _evolve_on_validation(
    val_shots: int = 20_000,
    val_seed: int = 1001,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select PinForge-CavityMWPM parameters strictly on validation split (seed=1001)."""
    val_cells = [(3, 0.005), (5, 0.005)]
    candidates: list[tuple[str, str, dict[str, Any]]] = [
        (
            "bp_proj_d025_s085",
            "cavity_bp_proj",
            {
                "iters": 20,
                "damping": 0.25,
                "scale": 0.85,
                "mix_prior": 0.0,
                "direct_exit": True,
                "llr_clip": 30.0,
            },
        ),
        (
            "relay_12_s085_d020",
            "cavity_relay_corr",
            {
                "n_legs": 12,
                "leg0_iters": 18,
                "leg_iters": 14,
                "max_solutions": 2,
                "scale": 0.85,
                "damping": 0.20,
                "gamma_low": -0.30,
                "gamma_high": 0.70,
                "energy_gate": 999.0,
                "dirty_eps": 0.10,
                "llr_clip": 30.0,
            },
        ),
        (
            "relay_16_s085_d020",
            "cavity_relay_corr",
            {
                "n_legs": 16,
                "leg0_iters": 20,
                "leg_iters": 16,
                "max_solutions": 3,
                "scale": 0.85,
                "damping": 0.20,
                "gamma_low": -0.30,
                "gamma_high": 0.70,
                "energy_gate": 999.0,
                "dirty_eps": 0.10,
                "llr_clip": 30.0,
            },
        ),
        (
            "relay_16_s082_d025",
            "cavity_relay_corr",
            {
                "n_legs": 16,
                "leg0_iters": 20,
                "leg_iters": 16,
                "max_solutions": 3,
                "scale": 0.82,
                "damping": 0.25,
                "gamma_low": -0.35,
                "gamma_high": 0.65,
                "energy_gate": 999.0,
                "dirty_eps": 0.08,
                "llr_clip": 30.0,
            },
        ),
        (
            "relay_20_s088_d020",
            "cavity_relay_corr",
            {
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
            },
        ),
    ]

    val_data = []
    for d, p in val_cells:
        dem = compile_stim_dem(d, p)
        s = _cell_seed(val_seed, d, p)
        dets, obs = dem.circuit.compile_detector_sampler(seed=s).sample(
            val_shots, separate_observables=True
        )
        dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
        obs1 = np.ascontiguousarray(obs[:, 0], dtype=np.uint8)
        mwpm_p, mwpm_us = decode_pymatching_mwpm(dem, dets_u8)
        corr_p, corr_us = decode_pymatching_corr(dem, dets_u8)
        val_data.append((d, p, dem, dets_u8, obs1, mwpm_p, mwpm_us, corr_p, corr_us))
        print(
            f"[val] d={d} p={p:.3f} ({val_shots} shots) | "
            f"MWPM={np.mean(mwpm_p != obs1):.5f} ({mwpm_us:.2f} us) | "
            f"Corr={np.mean(corr_p != obs1):.5f} ({corr_us:.2f} us)",
            flush=True,
        )

    trials: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    for cid, fam, params in candidates:
        lers = []
        lats = []
        per_cell = {}
        for d, p, dem, dets_u8, obs1, _, _, corr_p, _ in val_data:
            preds, us, meta = decode_pinforge_cavity(
                dem,
                dets_u8,
                mechanism_family=fam,
                params=params,
                seed=val_seed + d * 19,
                fallback_preds=corr_p,
            )
            ler = float(np.mean(preds != obs1))
            lers.append(ler)
            lats.append(us)
            per_cell[f"d{d}_p{p:.3f}"] = {
                "ler": ler,
                "latency_us_per_shot": us,
                "bp_convergence_rate": meta["bp_convergence_rate"],
            }
        rec = {
            "candidate_id": cid,
            "mechanism_family": fam,
            "params": params,
            "mean_ler": float(np.mean(lers)),
            "mean_latency_us": float(np.mean(lats)),
            "cells": per_cell,
        }
        trials.append(rec)
        print(
            f"  [val] {cid:22s} | mean_ler={rec['mean_ler']:.5f} | "
            f"d3={per_cell['d3_p0.005']['ler']:.5f} d5={per_cell['d5_p0.005']['ler']:.5f} | "
            f"avg_us={rec['mean_latency_us']:.1f}",
            flush=True,
        )
        if best_entry is None or rec["mean_ler"] < best_entry["mean_ler"]:
            best_entry = rec

    assert best_entry is not None
    print(f"[val] Winner: {best_entry['candidate_id']} (mean_ler={best_entry['mean_ler']:.5f})", flush=True)
    return best_entry, trials


def _run_held_out_grid(
    winner: dict[str, Any],
    *,
    distances: tuple[int, ...] = (3, 5, 7),
    ps: tuple[float, ...] = (0.002, 0.003, 0.005, 0.007),
    test_shots: int = 100_000,
    test_seed: int = 20261222,
    run_naive_bp: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run strictly unseen held-out test benchmark across all (d, p) cells."""
    cells_out: list[dict[str, Any]] = []
    agg_obs: list[np.ndarray] = []
    agg_mwpm: list[np.ndarray] = []
    agg_corr: list[np.ndarray] = []
    agg_naive: list[np.ndarray] = []
    agg_pf: list[np.ndarray] = []

    fam = winner["mechanism_family"]
    params = winner["params"]

    for d in distances:
        for p in ps:
            dem = compile_stim_dem(d, p)
            cseed = _cell_seed(test_seed, d, p)
            sampler = dem.circuit.compile_detector_sampler(seed=cseed)
            dets, obs = sampler.sample(test_shots, separate_observables=True)
            dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
            obs1 = np.ascontiguousarray(obs[:, 0], dtype=np.uint8)

            mwpm_p, mwpm_us = decode_pymatching_mwpm(dem, dets_u8)
            corr_p, corr_us = decode_pymatching_corr(dem, dets_u8)

            naive_stats: dict[str, Any] | None = None
            vs_naive: dict[str, Any] | None = None
            naive_p: np.ndarray | None = None
            if run_naive_bp:
                naive_p, naive_us, naive_meta = decode_naive_bp_mwpm(
                    dem, dets_u8, iters=10, llr_clip=float(params.get("llr_clip", 30.0))
                )
                naive_stats = {**decoder_stats(obs1, naive_p, naive_us), **naive_meta}

            pf_p, pf_us, pf_meta = decode_pinforge_cavity(
                dem,
                dets_u8,
                mechanism_family=fam,
                params=params,
                seed=cseed,
                fallback_preds=corr_p,
            )

            vs_mwpm = comparison_vs_baseline(obs1, mwpm_p, pf_p)
            vs_corr = comparison_vs_baseline(obs1, corr_p, pf_p)
            if naive_p is not None:
                vs_naive = comparison_vs_baseline(obs1, naive_p, pf_p)

            cell_rec = {
                "distance": d,
                "rounds": d,
                "p": p,
                "shots": test_shots,
                "seed": cseed,
                "num_detectors": dem.n_det,
                "num_hypergraph_errors": dem.n_err,
                "degree_histogram": dem.degree_histogram,
                "hyperedge_3plus_fraction": dem.hyperedge_fraction,
                "pymatching_mwpm": decoder_stats(obs1, mwpm_p, mwpm_us),
                "pymatching_corr": decoder_stats(obs1, corr_p, corr_us),
                "naive_bp_mwpm": naive_stats,
                "pinforge_cavity_mwpm": {**decoder_stats(obs1, pf_p, pf_us), **pf_meta},
                "vs_pymatching_mwpm": vs_mwpm,
                "vs_pymatching_corr": vs_corr,
                "vs_naive_bp_mwpm": vs_naive,
            }
            cells_out.append(cell_rec)

            agg_obs.append(obs1)
            agg_mwpm.append(mwpm_p)
            agg_corr.append(corr_p)
            agg_pf.append(pf_p)
            if naive_p is not None:
                agg_naive.append(naive_p)

            m_ler = cell_rec["pymatching_mwpm"]["ler"]
            c_ler = cell_rec["pymatching_corr"]["ler"]
            p_ler = cell_rec["pinforge_cavity_mwpm"]["ler"]
            n_str = f" | NaiveBP={naive_stats['ler']:.5f}" if naive_stats else ""
            print(
                f"[test] d={d} p={p:.3f} ({test_shots}) | "
                f"MWPM={m_ler:.5f} ({mwpm_us:.2f}us) | Corr={c_ler:.5f} ({corr_us:.2f}us){n_str} | "
                f"PinForge={p_ler:.5f} ({pf_us:.1f}us, conv={pf_meta['bp_convergence_rate']:.4f}) | "
                f"vsMWPM={vs_mwpm['rel_ler_reduction_pct']:+5.1f}% "
                f"(p={vs_mwpm['mcnemar']['p_value']:.2e}, "
                f"{vs_mwpm['mcnemar']['n10_fixed']}/{vs_mwpm['mcnemar']['n01_broken']}) | "
                f"vsCorr={vs_corr['rel_ler_reduction_pct']:+5.1f}% "
                f"(p={vs_corr['mcnemar']['p_value']:.2e})",
                flush=True,
            )

    # Error suppression factor Lambda = LER(d) / LER(d+2) per p
    suppression_by_p: dict[str, Any] = {}
    lookup = {(c["distance"], c["p"]): c for c in cells_out}
    for p in ps:
        entry: dict[str, Any] = {}
        for d_lo, d_hi in [(3, 5), (5, 7)]:
            if (d_lo, p) in lookup and (d_hi, p) in lookup:
                c_lo, c_hi = lookup[(d_lo, p)], lookup[(d_hi, p)]
                ratios = {}
                for dec_k in ("pymatching_mwpm", "pymatching_corr", "pinforge_cavity_mwpm"):
                    lo_l = c_lo[dec_k]["ler"]
                    hi_l = c_hi[dec_k]["ler"]
                    ratios[dec_k] = float(lo_l / hi_l) if hi_l > 0.0 else None
                entry[f"lambda_d{d_lo}_to_d{d_hi}"] = ratios
        suppression_by_p[f"{p:.3f}"] = entry

    all_obs = np.concatenate(agg_obs)
    all_mwpm = np.concatenate(agg_mwpm)
    all_corr = np.concatenate(agg_corr)
    all_pf = np.concatenate(agg_pf)
    summary: dict[str, Any] = {
        "total_shots": int(len(all_obs)),
        "num_cells": len(cells_out),
        "wins_vs_pymatching_mwpm": sum(
            1 for c in cells_out if c["vs_pymatching_mwpm"]["rel_ler_reduction_pct"] > 0
        ),
        "wins_vs_pymatching_corr": sum(
            1 for c in cells_out if c["vs_pymatching_corr"]["rel_ler_reduction_pct"] > 0
        ),
        "pooled_mwpm_ler": float(np.mean(all_mwpm != all_obs)),
        "pooled_corr_ler": float(np.mean(all_corr != all_obs)),
        "pooled_pinforge_ler": float(np.mean(all_pf != all_obs)),
        "pooled_vs_pymatching_mwpm": comparison_vs_baseline(all_obs, all_mwpm, all_pf),
        "pooled_vs_pymatching_corr": comparison_vs_baseline(all_obs, all_corr, all_pf),
        "suppression_lambda": suppression_by_p,
    }
    if agg_naive:
        all_naive = np.concatenate(agg_naive)
        summary["pooled_naive_bp_ler"] = float(np.mean(all_naive != all_obs))
        summary["pooled_vs_naive_bp_mwpm"] = comparison_vs_baseline(all_obs, all_naive, all_pf)
        summary["wins_vs_naive_bp_mwpm"] = sum(
            1 for c in cells_out if c["vs_naive_bp_mwpm"]["rel_ler_reduction_pct"] > 0
        )
    return cells_out, summary


def _run_generalization_checks(
    winner: dict[str, Any], shots: int = 20_000, seed: int = 314159
) -> dict[str, Any]:
    """Verify generalization beyond surface_code:rotated_memory_x."""
    fam = winner["mechanism_family"]
    params = winner["params"]
    out: dict[str, Any] = {}

    # 1. surface_code:rotated_memory_z (d=5, p=0.005)
    dem_z = compile_stim_dem(5, 0.005, task="surface_code:rotated_memory_z")
    dets_z, obs_z = dem_z.circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True
    )
    dets_z_u8 = np.ascontiguousarray(dets_z, dtype=np.uint8)
    obs_z1 = np.ascontiguousarray(obs_z[:, 0], dtype=np.uint8)
    mwpm_z, mwpm_z_us = decode_pymatching_mwpm(dem_z, dets_z_u8)
    corr_z, corr_z_us = decode_pymatching_corr(dem_z, dets_z_u8)
    pf_z, pf_z_us, pf_z_meta = decode_pinforge_cavity(
        dem_z, dets_z_u8, mechanism_family=fam, params=params, seed=seed, fallback_preds=corr_z
    )
    out["surface_code_rotated_memory_z_d5_p0.005"] = {
        "task": "surface_code:rotated_memory_z",
        "distance": 5,
        "p": 0.005,
        "shots": shots,
        "seed": seed,
        "decomposable": True,
        "pymatching_mwpm": decoder_stats(obs_z1, mwpm_z, mwpm_z_us),
        "pymatching_corr": decoder_stats(obs_z1, corr_z, corr_z_us),
        "pinforge_cavity_mwpm": {**decoder_stats(obs_z1, pf_z, pf_z_us), **pf_z_meta},
        "vs_pymatching_mwpm": comparison_vs_baseline(obs_z1, mwpm_z, pf_z),
        "vs_pymatching_corr": comparison_vs_baseline(obs_z1, corr_z, pf_z),
    }
    print(
        f"[gen] rotated_memory_z d=5 p=0.005 ({shots}) | "
        f"MWPM={out['surface_code_rotated_memory_z_d5_p0.005']['pymatching_mwpm']['ler']:.5f} | "
        f"Corr={out['surface_code_rotated_memory_z_d5_p0.005']['pymatching_corr']['ler']:.5f} | "
        f"PinForge={out['surface_code_rotated_memory_z_d5_p0.005']['pinforge_cavity_mwpm']['ler']:.5f} | "
        f"vsMWPM={out['surface_code_rotated_memory_z_d5_p0.005']['vs_pymatching_mwpm']['rel_ler_reduction_pct']:+5.1f}%",
        flush=True,
    )

    # 2. Non-decomposable color_code:memory_xyz (d=5, p=0.003) - PyMatching raises ValueError!
    dem_c = compile_stim_dem(5, 0.003, task="color_code:memory_xyz")
    c_shots = min(shots, 10_000)
    dets_c, obs_c = dem_c.circuit.compile_detector_sampler(seed=seed + 1).sample(
        c_shots, separate_observables=True
    )
    dets_c_u8 = np.ascontiguousarray(dets_c, dtype=np.uint8)
    obs_c1 = np.ascontiguousarray(obs_c[:, 0], dtype=np.uint8)
    pf_c, pf_c_us, pf_c_meta = decode_pinforge_cavity(
        dem_c,
        dets_c_u8,
        mechanism_family="cavity_relay_osd",
        params={**params, "osd_cs_order": 16},
        seed=seed + 1,
    )
    out["color_code_memory_xyz_d5_p0.003"] = {
        "task": "color_code:memory_xyz",
        "distance": 5,
        "p": 0.003,
        "shots": c_shots,
        "seed": seed + 1,
        "decomposable": dem_c.decomposable,
        "pymatching_supported": dem_c.decomposable,
        "pymatching_note": "PyMatching raises ValueError: undecomposable 3+ symptom color-code hyperedges.",
        "degree_histogram": dem_c.degree_histogram,
        "raw_error_rate_no_decoder": float(np.mean(obs_c1 != 0)),
        "pinforge_cavity_osd": {**decoder_stats(obs_c1, pf_c, pf_c_us), **pf_c_meta},
    }
    print(
        f"[gen] color_code:memory_xyz d=5 p=0.003 ({c_shots}) | decomposable={dem_c.decomposable} | "
        f"raw_obs_flip={out['color_code_memory_xyz_d5_p0.003']['raw_error_rate_no_decoder']:.5f} | "
        f"PinForge={out['color_code_memory_xyz_d5_p0.003']['pinforge_cavity_osd']['ler']:.5f} "
        f"({pf_c_us:.1f} us, conv={pf_c_meta['bp_convergence_rate']:.4f})",
        flush=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PinForge Mission #1 Stim QEC benchmark.")
    parser.add_argument("--val-shots", type=int, default=20_000)
    parser.add_argument("--test-shots", type=int, default=100_000)
    parser.add_argument("--gen-shots", type=int, default=20_000)
    parser.add_argument("--val-seed", type=int, default=1001)
    parser.add_argument("--test-seed", type=int, default=20261222)
    parser.add_argument("--skip-naive-bp", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "stim_qec_results.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    warmup_numba_kernels(3, 0.005)

    winner, val_trials = _evolve_on_validation(val_shots=args.val_shots, val_seed=args.val_seed)
    cells, summary = _run_held_out_grid(
        winner,
        distances=(3, 5, 7),
        ps=(0.002, 0.003, 0.005, 0.007),
        test_shots=args.test_shots,
        test_seed=args.test_seed,
        run_naive_bp=not args.skip_naive_bp,
    )
    gen_checks = _run_generalization_checks(winner, shots=args.gen_shots)
    elapsed_s = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "mission": "pinforge_mission_1_stim_qec",
        "benchmark_task": "surface_code:rotated_memory_x",
        "noise_model": (
            "uniform circuit-level depolarizing "
            "(after_clifford=after_reset=before_measure=before_round_data=p)"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "numpy": np.__version__,
            "has_numba": HAS_NUMBA,
        },
        "protocol": {
            "val_shots_per_cell": args.val_shots,
            "val_seed": args.val_seed,
            "test_shots_per_cell": args.test_shots,
            "test_seed": args.test_seed,
            "distances": [3, 5, 7],
            "error_rates": [0.002, 0.003, 0.005, 0.007],
            "latency_disclosure": (
                "PyMatching decode_batch uses single-thread C++ sparse blossom; "
                "PinForge CavityMWPM uses Numba multi-core prange (wall-clock batch latency / shots); "
                "Naive-BP-MWPM uses Numba parallel BP + multi-process PyMatching reweighting."
            ),
        },
        "validation_winner": winner,
        "validation_trials": val_trials,
        "summary": summary,
        "cells": cells,
        "generalization_checks": gen_checks,
        "total_runtime_seconds": elapsed_s,
    }

    sealed = seal_ledger(payload, key_id="pinforge-stim-qec")
    if not verify_ledger(sealed):
        raise RuntimeError("Sealed stim_qec_results.json failed Ed25519/Merkle self-verification.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[sealed] {args.output} | runtime={elapsed_s:.1f}s | "
        f"merkle_root={sealed['merkle_root']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
