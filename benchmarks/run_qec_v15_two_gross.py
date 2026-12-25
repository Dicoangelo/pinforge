"""PinForge QEC v1.5 Larger Gross-Family Generalization Benchmark Suite.

Evaluates the exact unchanged PinForge-CavityOSD v1.3 presets (`PFv13-HQ` and
`PFv13-Fast`, zero per-code or per-cell retuning) against unmodified Roffe
`ldpc 2.4.1` (`BP+OSD-7`, `BP+LSD-0`) and IBM `relay-bp 0.3.0` (`RB1`, `RB5`)
on two larger/distinct Bivariate Bicycle codes from Bravyi et al. (Nature 2024,
Table 1), proving decoder dominance is not an artifact of `[[144, 12, 12]]`:

  Suite 1: IBM `[[108, 8, 10]]` (l=9, m=6, 216 physical qubits, R=10 Z-sector,
           594 x 5,508, 18,144 nnz, k=8 observables):
             - p = 0.003: 2,000 unseen shots
             - p = 0.004: 3,000 unseen shots
             - p = 0.005: 1,500 unseen shots
             All 6 decoders (`PFv13-HQ`, `PFv13-Fast`, `BP+OSD-7`, `BP+LSD-0`,
             `IBM RB1`, `IBM RB5`).

  Suite 2: IBM `[[288, 12, 18]]` Two-Gross Code (l=12, m=12, 576 physical
           qubits, R=18 Z-sector, 2,736 x 26,208, 86,400 nnz, k=12 observables):
             - p = 0.003: 1,000 unseen shots
             - p = 0.004: 1,500 unseen shots
             - p = 0.005:   500 unseen shots
             All 5 full-scale decoders (`PFv13-HQ`, `PFv13-Fast`, `IBM RB1`,
             `IBM RB5`, `BP+LSD-0`) plus a solo 1T `BP+OSD-7` probe (15 shots/cell;
             full 1,500-shot OSD-7 on 2,736x26,208 takes >2 hours at 5.5-15 s/shot).

Outputs Ed25519 + RFC 6962 Merkle sealed `benchmarks/qec_v15_two_gross_results.json`
(`key_id="pinforge-qec-v15-two-gross"`).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import ldpc  # noqa: E402
import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import sinter  # noqa: E402
import stim  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_qec_v13_sota as v13  # noqa: E402
import run_qec_v14_prestige as v14  # noqa: E402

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

DEFAULT_BB108_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.003, 2000),
    (0.004, 3000),
    (0.005, 1500),
)
DEFAULT_TWOGROSS_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.003, 1000),
    (0.004, 1500),
    (0.005, 500),
)


def _run_code_suite(
    *,
    code_name: str,
    code_label: str,
    rounds: int,
    k_obs: int,
    seed_tag: int,
    schedule: tuple[tuple[float, int], ...],
    base_seed: int,
    n_stat_workers: int,
    full_osd7: bool,
    osd7_probe_shots: int = 15,
    cnot_schedule: Depth7Schedule | str = LEGACY_V15_DEPTH7_SCHEDULE,
) -> dict[str, Any]:
    verif = verify_bb_circuit_noiseless(
        code_name, rounds=rounds, schedule=cnot_schedule, noiseless_shots=1000
    )
    total_shots = sum(n for _, n in schedule)
    print(
        f"\n=== Suite: {code_label} ({code_name}) R={rounds} Z-sector ({total_shots} total shots) | "
        f"qubits={verif['num_qubits']} k={verif['num_observables']} "
        f"noiseless_flips={verif['noiseless_detector_flips']}/{verif['noiseless_observable_flips']} ===",
        flush=True,
    )

    dec_keys: tuple[str, ...] = (
        (
            "pinforge_v13_hq",
            "pinforge_v13_fast",
            "ldpc_bp_osd7",
            "ldpc_bp_lsd0",
            "ibm_relay_bp_s1",
            "ibm_relay_bp_s5",
        )
        if full_osd7
        else (
            "pinforge_v13_hq",
            "pinforge_v13_fast",
            "ldpc_bp_lsd0",
            "ibm_relay_bp_s1",
            "ibm_relay_bp_s5",
        )
    )
    cells: list[dict[str, Any]] = []
    agg_true_all: list[np.ndarray] = []
    agg_preds_all: dict[str, list[np.ndarray]] = {k: [] for k in dec_keys}

    for p, shots in schedule:
        t_cell = time.perf_counter()
        dem = compile_bb_circuit_dem(
            code_name, p, rounds=rounds, sector="Z", schedule=cnot_schedule, verify_noiseless=False
        )
        cseed = v13._cell_seed(base_seed, seed_tag, p)
        dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=cseed).sample(
            shots, separate_observables=True
        )
        dets_z = np.ascontiguousarray(dets_all[:, dem.detector_indices], dtype=np.uint8)
        true_m = bits_to_u64_mask(obs_all)

        t_pf = min(shots, 60 if full_osd7 else 30)
        t_osd = min(shots, 25 if full_osd7 else osd7_probe_shots)
        t_lsd = min(shots, 40 if full_osd7 else 25)
        t_rb = min(shots, 40 if full_osd7 else 25)

        print(
            f"\n--- [{code_name} p={p:.3f} n={shots} seed={cseed} "
            f"{dem.n_det}x{dem.n_err} nnz={dem.H_csc.nnz}] ---",
            flush=True,
        )

        t0 = time.perf_counter()
        pfh_m, pfh_st, pfh_1t, pfh_8t, pfh_diag = v13._run_pinforge_variant(
            dem, dets_z, v13.PFV13_HQ_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-HQ   done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pfh_1t/1000:.2f}ms 8T={pfh_8t/1000:.2f}ms)",
            flush=True,
        )

        t0 = time.perf_counter()
        pff_m, pff_st, pff_1t, pff_8t, pff_diag = v13._run_pinforge_variant(
            dem, dets_z, v13.PFV13_FAST_CONFIG, seed=cseed, t_1t=t_pf
        )
        print(
            f"  PF-Fast done in {time.perf_counter() - t0:6.1f}s "
            f"(1T={pff_1t/1000:.2f}ms 8T={pff_8t/1000:.2f}ms)",
            flush=True,
        )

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
        print(f"  LSD0    done in {time.perf_counter() - t0:6.1f}s (1T={lsd_1t/1000:.2f}ms)", flush=True)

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
        print(f"  RB1     done in {time.perf_counter() - t0:6.1f}s (1T={rb1_1t/1000:.2f}ms)", flush=True)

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
        print(f"  RB5     done in {time.perf_counter() - t0:6.1f}s (1T={rb5_1t/1000:.2f}ms)", flush=True)

        osd_probe: dict[str, Any] | None = None
        osd_m = osd_c = None
        osd_1t = 0.0
        osd_tn = 0
        t0 = time.perf_counter()
        if full_osd7:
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
            print(f"  OSD7    done in {time.perf_counter() - t0:6.1f}s (1T={osd_1t/1000:.2f}ms)", flush=True)
        else:
            p_n = min(osd7_probe_shots, shots)
            osd_pm, osd_pc, osd_p1t, osd_ptn = v13._run_external_decoder(
                "ldpc_osd7",
                v13.LDPC_OSD7_CONFIG,
                dem.H_csc,
                dem.probs,
                dem.obs_matrix,
                dets_z[:p_n],
                timing_shots=p_n,
                n_stat_workers=1,
            )
            osd_1t = osd_p1t
            osd_probe = {
                "probe_shots": p_n,
                "errors": int(np.sum(osd_pm != true_m[:p_n])),
                "bp_converged_rate": float(np.mean(osd_pc)),
                "us_per_shot_1t": float(osd_p1t),
                "speedup_1t_hq_vs_osd7_probe": float(osd_p1t / max(pfh_1t, 1e-9)),
                "speedup_1t_fast_vs_osd7_probe": float(osd_p1t / max(pff_1t, 1e-9)),
                "note": (
                    "Solo 1T probe on first shots; full batch omitted due to "
                    "multi-second per-shot OSD-7 latency."
                ),
            }
            print(
                f"  OSD7-P  done in {time.perf_counter() - t0:6.1f}s "
                f"({osd_probe['errors']}/{p_n} err, 1T={osd_p1t/1000:.2f}ms)",
                flush=True,
            )

        dec_entries: dict[str, Any] = {
            "pinforge_v13_hq": v14._block_stats_v14(
                true_m,
                pfh_m,
                pfh_st,
                rounds=rounds,
                k_obs=k_obs,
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
            "pinforge_v13_fast": v14._block_stats_v14(
                true_m,
                pff_m,
                pff_st,
                rounds=rounds,
                k_obs=k_obs,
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
            "ldpc_bp_lsd0": v14._block_stats_v14(
                true_m, lsd_m, lsd_c, rounds=rounds, k_obs=k_obs, us_1t=lsd_1t, timed_shots=lsd_tn
            ),
            "ibm_relay_bp_s1": v14._block_stats_v14(
                true_m, rb1_m, rb1_c, rounds=rounds, k_obs=k_obs, us_1t=rb1_1t, timed_shots=rb1_tn
            ),
            "ibm_relay_bp_s5": v14._block_stats_v14(
                true_m, rb5_m, rb5_c, rounds=rounds, k_obs=k_obs, us_1t=rb5_1t, timed_shots=rb5_tn
            ),
        }
        if full_osd7 and osd_m is not None and osd_c is not None:
            dec_entries["ldpc_bp_osd7"] = v14._block_stats_v14(
                true_m, osd_m, osd_c, rounds=rounds, k_obs=k_obs, us_1t=osd_1t, timed_shots=osd_tn
            )

        pred_map = {
            "pinforge_v13_hq": pfh_m,
            "pinforge_v13_fast": pff_m,
            "ldpc_bp_lsd0": lsd_m,
            "ibm_relay_bp_s1": rb1_m,
            "ibm_relay_bp_s5": rb5_m,
        }
        if full_osd7 and osd_m is not None:
            pred_map["ldpc_bp_osd7"] = osd_m

        comparisons: dict[str, Any] = {}
        for cand_k in ("pinforge_v13_hq", "pinforge_v13_fast"):
            for base_k in dec_keys:
                if base_k in ("pinforge_v13_hq", "pinforge_v13_fast"):
                    continue
                comparisons[f"{cand_k}_vs_{base_k}"] = v13._compare_block(
                    true_m, pred_map[base_k], pred_map[cand_k]
                )

        speedups_1t = {
            "hq_vs_lsd0": float(lsd_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb5": float(rb5_1t / max(pfh_1t, 1e-9)),
            "hq_vs_rb1": float(rb1_1t / max(pfh_1t, 1e-9)),
            "hq_vs_osd7": float(osd_1t / max(pfh_1t, 1e-9)),
            "fast_vs_lsd0": float(lsd_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb5": float(rb5_1t / max(pff_1t, 1e-9)),
            "fast_vs_rb1": float(rb1_1t / max(pff_1t, 1e-9)),
            "fast_vs_osd7": float(osd_1t / max(pff_1t, 1e-9)),
        }
        speedups_8t = {
            "hq_8t_vs_rb5_1t": float(rb5_1t / max(pfh_8t, 1e-9)),
            "hq_8t_vs_osd7_1t": float(osd_1t / max(pfh_8t, 1e-9)),
            "fast_8t_vs_rb5_1t": float(rb5_1t / max(pff_8t, 1e-9)),
            "fast_8t_vs_osd7_1t": float(osd_1t / max(pff_8t, 1e-9)),
        }

        cell: dict[str, Any] = {
            "p": float(p),
            "shots": int(shots),
            "seed": int(cseed),
            "dem_shape": [int(dem.n_det), int(dem.n_err)],
            "dem_nnz": int(dem.H_csc.nnz),
            "decoders": dec_entries,
            "comparisons": comparisons,
            "speedups_1t": speedups_1t,
            "speedups_8t": speedups_8t,
            "cell_wall_s": round(time.perf_counter() - t_cell, 2),
        }
        if osd_probe is not None:
            cell["ldpc_bp_osd7_probe"] = osd_probe
        cells.append(cell)

        agg_true_all.append(true_m)
        for k in dec_keys:
            agg_preds_all[k].append(pred_map[k])

        summary = " | ".join(
            f"{k}={dec_entries[k]['errors']}/{shots} ({dec_entries[k]['latency_us_per_shot_1t']/1000:.1f}ms)"
            for k in dec_keys
        )
        print(f"  RESULT [{code_name} p={p:.3f}]: {summary}", flush=True)

    cat_true = np.concatenate(agg_true_all)
    pooled_all: dict[str, Any] = {
        "total_shots": int(cat_true.size),
        "errors_by_decoder": {k: int(np.sum(np.concatenate(agg_preds_all[k]) != cat_true)) for k in dec_keys},
        "comparisons": {},
    }
    for cand_k in ("pinforge_v13_hq", "pinforge_v13_fast"):
        for base_k in dec_keys:
            if base_k in ("pinforge_v13_hq", "pinforge_v13_fast"):
                continue
            pooled_all["comparisons"][f"{cand_k}_vs_{base_k}"] = v13._compare_block(
                cat_true, np.concatenate(agg_preds_all[base_k]), np.concatenate(agg_preds_all[cand_k])
            )

    wls_fits = {k: v14.fit_loglog_power_law(cells, k) for k in dec_keys}
    return {
        "code": code_name,
        "label": code_label,
        "rounds": int(rounds),
        "k_observables": int(k_obs),
        "noiseless_verification": verif,
        "total_shots": int(total_shots),
        "full_osd7": bool(full_osd7),
        "cells": cells,
        "pooled_all": pooled_all,
        "wls_loglog_fits": wls_fits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PinForge QEC v1.5 Larger Gross-Family Sweep.")
    parser.add_argument("--base-seed", type=int, default=20261501)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--out", type=str, default=str(BENCH_DIR / "qec_v15_two_gross_results.json"))
    parser.add_argument(
        "--schedule",
        choices=tuple(DEPTH7_SCHEDULES.keys()),
        default="legacy-v15",
        help="Depth-7 BB CNOT schedule (default: legacy-v15 for exact Receipt #11 reproduction).",
    )
    parser.add_argument("--smoke", action="store_true", help="Run tiny 20-shot smoke check")
    args = parser.parse_args()
    _, cnot_sched = resolve_depth7_schedule(args.schedule)

    t_start = time.perf_counter()
    build_native(force=False)
    ninfo = native_info()

    bb108_sched = ((0.004, 20), (0.005, 20)) if args.smoke else DEFAULT_BB108_SCHEDULE
    twogross_sched = ((0.004, 15), (0.005, 15)) if args.smoke else DEFAULT_TWOGROSS_SCHEDULE
    probe_n = 3 if args.smoke else 15

    suite_bb108 = _run_code_suite(
        code_name="bb_108",
        code_label="[[108, 8, 10]]",
        rounds=10,
        k_obs=8,
        seed_tag=10810,
        schedule=bb108_sched,
        base_seed=args.base_seed,
        n_stat_workers=args.workers,
        full_osd7=True,
        cnot_schedule=cnot_sched,
    )
    suite_twogross = _run_code_suite(
        code_name="two_gross_288",
        code_label="[[288, 12, 18]] Two-Gross",
        rounds=18,
        k_obs=12,
        seed_tag=28818,
        schedule=twogross_sched,
        base_seed=args.base_seed,
        n_stat_workers=args.workers,
        full_osd7=False,
        osd7_probe_shots=probe_n,
        cnot_schedule=cnot_sched,
    )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "mission": "pinforge_qec_v15_larger_gross_family",
        "version": "1.5.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_seed": int(args.base_seed),
        "total_unseen_shots": int(suite_bb108["total_shots"] + suite_twogross["total_shots"]),
        "total_runtime_s": elapsed_s,
        "universal_presets_unchanged_from_v13": True,
        "pinforge_v13_hq_config": copy.deepcopy(v13.PFV13_HQ_CONFIG),
        "pinforge_v13_fast_config": copy.deepcopy(v13.PFV13_FAST_CONFIG),
        "library_versions": {
            "stim": getattr(stim, "__version__", "unknown"),
            "pymatching": getattr(pymatching, "__version__", "unknown"),
            "sinter": getattr(sinter, "__version__", "unknown"),
            "ldpc": getattr(ldpc, "__version__", "unknown"),
            "relay_bp": "0.3.0",
            "native_abi": ninfo.get("abi_version"),
        },
        "suite1_bb108_r10_z": suite_bb108,
        "suite2_two_gross_288_r18_z": suite_twogross,
    }
    sealed = seal_ledger(payload, key_id="pinforge-qec-v15-two-gross")
    assert verify_ledger(sealed), "Ed25519 + Merkle verification failed!"
    rep = verify_ledger_report(sealed)
    assert rep["valid"], f"Ledger verification report invalid: {rep}"

    out_text = json.dumps(sealed, indent=2) + "\n"
    v14._check_json_hygiene(out_text)
    out_path = Path(args.out)
    out_path.write_text(out_text, encoding="utf-8")
    print(
        f"\nSEALED RECEIPT #11 WRITTEN: {out_path.name} ({out_path.stat().st_size:,} B) | "
        f"shots={payload['total_unseen_shots']} | runtime={elapsed_s:.1f}s | merkle={sealed['merkle_root']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
