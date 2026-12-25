"""Unified command-line interface for PinForge v1.6.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pinforge import __version__
from pinforge.compiler import BenchmarkMission, PinForgeCompiler, RosenbrockParetoMission
from pinforge.crypto import verify_ledger_report
from pinforge.exterior import ExteriorMechanismMiner

DEFAULT_CAVITY_PARAMS: dict[str, Any] = {
    "n_legs": 20,
    "leg0_iters": 20,
    "leg_iters": 20,
    "max_solutions": 5,
    "scale": 0.88,
    "damping": 0.20,
    "gamma_low": -0.30,
    "gamma_high": 0.70,
    "energy_gate": 999.0,
    "dirty_eps": 0.10,
    "llr_clip": 30.0,
}

TURBO_CAVITY_PARAMS: dict[str, Any] = {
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

_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
_PAPERS_DIR = Path(__file__).resolve().parent.parent / "papers"
_PAPER_FILES = ("pinforge_qec_sota.pdf", "pinforge_kvcache_sota.pdf")


def _package_version(pkg: str) -> str | None:
    try:
        import importlib.metadata as md

        return md.version(pkg)
    except Exception:
        return None


def _probe_live_index(ratio: int = 16) -> tuple[bool, int | None]:
    """Check whether the local compressed index archive exists and read its vector count."""
    import zipfile

    try:
        from pinforge.live_index import default_index_path

        idx_path = default_index_path(ratio)
        if not idx_path.is_file():
            return False, None
        with zipfile.ZipFile(idx_path, mode="r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        n_vec = manifest.get("n_vectors")
        return True, int(n_vec) if isinstance(n_vec, (int, float)) else None
    except Exception:
        return False, None


def _probe_environment() -> dict[str, Any]:
    stim_ver = _package_version("stim")
    pm_ver = _package_version("pymatching")
    sinter_ver = _package_version("sinter")
    numba_ver = _package_version("numba")
    qec_ready = bool(stim_ver and pm_ver)
    try:
        from pinforge.native import cpp_available

        cpp_ready = bool(cpp_available())
    except Exception:
        cpp_ready = False
    try:
        arxiv_ready = bool(ExteriorMechanismMiner().is_arxiv_available())
    except Exception:
        arxiv_ready = False
    qwen_ready = (_BENCHMARKS_DIR / "qwen_kvcache_results.json").is_file()
    qec_sota_ready = (_BENCHMARKS_DIR / "qec_sota_v12_results.json").is_file()
    kv_sota_ready = (_BENCHMARKS_DIR / "kv_sota_v12_results.json").is_file()
    qec_v13_ready = (_BENCHMARKS_DIR / "qec_v13_sota_results.json").is_file()
    kv_gpu_results_ready = (_BENCHMARKS_DIR / "kv_v13_gpu_results.json").is_file()
    sinter_plugin_ready = bool(sinter_ver and stim_ver and cpp_ready)
    papers_ready = all((_PAPERS_DIR / name).is_file() for name in _PAPER_FILES)
    live_idx_ready, live_idx_n_vec = _probe_live_index(16)

    return {
        "version": __version__,
        "stim_version": stim_ver,
        "pymatching_version": pm_ver,
        "sinter_version": sinter_ver,
        "numba_version": numba_ver,
        "qec_ready": qec_ready,
        "cpp_native_ready": cpp_ready,
        "gross_code_ready": cpp_ready,
        "sinter_plugin_ready": sinter_plugin_ready,
        "qwen_results_ready": qwen_ready,
        "qec_sota_ready": qec_sota_ready,
        "kv_sota_ready": kv_sota_ready,
        "qec_v13_ready": qec_v13_ready,
        "kv_gpu_results_ready": kv_gpu_results_ready,
        "papers_ready": papers_ready,
        "live_index_ready": live_idx_ready,
        "live_index_n_vectors": live_idx_n_vec,
        "arxiv_ready": arxiv_ready,
        "missions": [
            {
                "id": "stim_qec",
                "name": "Google Stim Circuit-Level QEC",
                "available": qec_ready,
                "primary_metric": "mean_ler (lower is better)",
                "secondary_metric": "latency_us_per_shot",
            },
            {
                "id": "qldpc_gross",
                "name": "IBM Bivariate Bicycle qLDPC Gross Code [[144,12,12]]",
                "available": cpp_ready,
                "primary_metric": "block_error_rate (lower is better)",
                "secondary_metric": "latency_us_per_shot",
            },
            {
                "id": "vector_quant",
                "name": "8x/16x/32x Vector & KV-Cache Compression",
                "available": True,
                "primary_metric": "recall_at_10 (higher is better)",
                "secondary_metric": "ip_mse (lower is better)",
            },
            {
                "id": "rosenbrock",
                "name": "4D Rosenbrock Pareto Optimization",
                "available": True,
                "primary_metric": "mean_loss (lower is better)",
                "secondary_metric": "compute_cost (lower is better)",
            },
        ],
    }


def load_verified_qec_winner_params() -> tuple[dict[str, Any], str]:
    """Return validated winner params from sealed stim_qec_results.json if valid."""
    path = _BENCHMARKS_DIR / "stim_qec_results.json"
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if verify_ledger_report(data).get("valid"):
                winner = data.get("validation_winner") or {}
                params = winner.get("params")
                if isinstance(params, dict) and params:
                    return dict(params), "sealed_validation_winner"
        except Exception:
            pass
    return dict(DEFAULT_CAVITY_PARAMS), "builtin_default"


def run_qec_head_to_head(
    *,
    distance: int = 5,
    p: float = 0.005,
    shots: int = 10_000,
    seed: int = 20261222,
    task: str = "surface_code:rotated_memory_x",
    include_naive_bp: bool = True,
    backend: str = "auto",
    turbo_fastpath: bool = False,
    n_threads: int = 8,
) -> dict[str, Any]:
    """Execute a live reproducible head-to-head on unmodified Google Stim + PyMatching."""
    import pymatching
    import stim

    from pinforge.missions.stim_qec import (
        comparison_vs_baseline,
        compile_stim_dem,
        decode_naive_bp_mwpm,
        decode_pinforge_cavity,
        decode_pymatching_corr,
        decode_pymatching_mwpm,
        decoder_stats,
        warmup_numba_kernels,
    )
    from pinforge.native import cpp_available

    if backend not in ("auto", "cpp", "numba"):
        raise ValueError(f"Unsupported backend {backend!r}; expected auto, cpp, or numba")
    has_cpp = bool(cpp_available())
    if backend == "cpp" and not has_cpp:
        raise RuntimeError("Native C++17 backend requested but no C++17 compiler/library is available.")
    use_cpp = (backend in ("auto", "cpp")) and has_cpp

    d = int(distance)
    p_val = float(p)
    n_shots = int(shots)
    seed_i = int(seed)
    if turbo_fastpath and use_cpp:
        pf_params = dict(TURBO_CAVITY_PARAMS)
        params_source = "v11_turbo_config"
    else:
        pf_params, params_source = load_verified_qec_winner_params()

    if not use_cpp:
        warmup_numba_kernels(3, 0.005)
    dem = compile_stim_dem(d, p_val, task=task)
    sampler = dem.circuit.compile_detector_sampler(seed=seed_i)
    dets, obs = sampler.sample(n_shots, separate_observables=True)
    dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
    obs1 = np.ascontiguousarray(obs[:, 0], dtype=np.uint8)

    result: dict[str, Any] = {
        "mission": "stim_qec",
        "task": task,
        "distance": d,
        "rounds": d,
        "p": p_val,
        "shots": n_shots,
        "seed": seed_i,
        "stim_version": stim.__version__,
        "pymatching_version": pymatching.__version__,
        "num_detectors": dem.n_det,
        "num_hypergraph_errors": dem.n_err,
        "degree_histogram": dem.degree_histogram,
        "hyperedge_3plus_fraction": round(float(dem.hyperedge_fraction), 6),
        "decomposable": bool(dem.decomposable),
        "params_source": params_source,
        "params": pf_params,
        "turbo_fastpath": bool(turbo_fastpath and use_cpp),
        "requested_backend": backend,
    }

    if dem.decomposable:
        mwpm_p, mwpm_us = decode_pymatching_mwpm(dem, dets_u8)
        corr_p, corr_us = decode_pymatching_corr(dem, dets_u8)
        result["pymatching_mwpm"] = decoder_stats(obs1, mwpm_p, mwpm_us)
        result["pymatching_corr"] = decoder_stats(obs1, corr_p, corr_us)

        if include_naive_bp:
            # Single-process chunking avoids macOS spawn overhead for interactive runs.
            naive_p, naive_us, naive_meta = decode_naive_bp_mwpm(
                dem,
                dets_u8,
                iters=10,
                llr_clip=float(pf_params.get("llr_clip", 30.0)),
                max_workers=1,
            )
            result["naive_bp_mwpm"] = {**decoder_stats(obs1, naive_p, naive_us), **naive_meta}
        else:
            naive_p = None
            result["naive_bp_mwpm"] = None

        pf_p, pf_us, pf_meta = decode_pinforge_cavity(
            dem,
            dets_u8,
            mechanism_family="cavity_relay_corr",
            params=pf_params,
            seed=seed_i,
            fallback_preds=None if use_cpp else corr_p,
            backend="cpp" if use_cpp else "numba",
            n_threads=int(n_threads),
            turbo_fastpath=bool(turbo_fastpath and use_cpp),
        )
        result["pinforge_cavity_mwpm"] = {**decoder_stats(obs1, pf_p, pf_us), **pf_meta}
        result["vs_pymatching_mwpm"] = comparison_vs_baseline(obs1, mwpm_p, pf_p)
        result["vs_pymatching_corr"] = comparison_vs_baseline(obs1, corr_p, pf_p)
        if naive_p is not None:
            result["vs_naive_bp_mwpm"] = comparison_vs_baseline(obs1, naive_p, pf_p)
    else:
        raw_flip_rate = float(np.mean(obs1 != 0))
        pf_p, pf_us, pf_meta = decode_pinforge_cavity(
            dem,
            dets_u8,
            mechanism_family="cavity_relay_osd",
            params={**pf_params, "osd_cs_order": 16},
            seed=seed_i,
            backend="cpp" if use_cpp else "numba",
            n_threads=int(n_threads),
            turbo_fastpath=bool(turbo_fastpath and use_cpp),
        )
        result["pymatching_mwpm"] = {"supported": False, "reason": "non_decomposable_hypergraph"}
        result["pymatching_corr"] = {"supported": False, "reason": "non_decomposable_hypergraph"}
        result["naive_bp_mwpm"] = None
        result["raw_error_rate_no_decoder"] = raw_flip_rate
        result["pinforge_cavity_mwpm"] = {**decoder_stats(obs1, pf_p, pf_us), **pf_meta}

    return result


def build_interactive_mission(
    mission_key: str,
    *,
    seed: int = 20261222,
    ratio: int = 16,
    dim: int = 256,
    val_shots: int = 2000,
    test_shots: int = 4000,
) -> BenchmarkMission:
    """Construct a fast, self-contained BenchmarkMission suitable for CLI or Web Studio."""
    if mission_key == "rosenbrock":
        return RosenbrockParetoMission(n_val_instances=24, n_test_instances=40)
    if mission_key == "vector_quant":
        from pinforge.missions.vector_quant import VectorQuantMission, make_synthetic_kv_dataset

        ds = make_synthetic_kv_dataset(
            seed=seed,
            n_train=1200,
            n_val=200,
            n_test=400,
            n_corpus=2000,
            dim=dim,
            n_clusters=48,
            zipf_alpha=0.40,
            n_outliers=max(8, dim // 42),
        )
        return VectorQuantMission(dataset=ds, ratio=ratio, seed=seed, include_pq_baseline=True)
    if mission_key == "stim_qec":
        from pinforge.missions.stim_qec import StimQECMission

        return StimQECMission(
            val_cells=((3, 0.005),),
            test_cells=((3, 0.005), (5, 0.005)),
            val_shots=int(val_shots),
            test_shots=int(test_shots),
        )
    raise KeyError(f"Unknown mission {mission_key!r}; expected stim_qec, vector_quant, or rosenbrock")


def _fmt_p(p_val: float | None) -> str:
    if p_val is None:
        return "n/a"
    if p_val < 1e-4:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def _cmd_missions(args: argparse.Namespace) -> int:
    env = _probe_environment()
    if args.json:
        print(json.dumps(env, indent=2))
        return 0
    print(f"PinForge v{env['version']}")
    print(
        f"  stim:        {env['stim_version'] or 'missing'}\n"
        f"  pymatching:  {env['pymatching_version'] or 'missing'}\n"
        f"  numba:       {env['numba_version'] or 'missing (NumPy fallback)'}\n"
        f"  cpp17_turbo: {'ready' if env['cpp_native_ready'] else 'unavailable (no compiler)'}\n"
        f"  qwen_sealed: {'ready' if env['qwen_results_ready'] else 'missing'}\n"
        f"  live_index:  "
        + (
            f"ready ({env['live_index_n_vectors']:,} vectors, 16x)"
            if env["live_index_ready"] and env["live_index_n_vectors"] is not None
            else ("ready" if env["live_index_ready"] else "not built locally")
        )
        + f"\n  arxiv_3.26m: {'ready' if env['arxiv_ready'] else 'offline (built-in catalog)'}"
    )
    print("\nAvailable missions:")
    for m in env["missions"]:
        status = "ready" if m["available"] else "missing optional deps"
        print(f"  - {m['id']:<14} [{status}] {m['name']}")
        print(f"      primary: {m['primary_metric']} | secondary: {m['secondary_metric']}")
    return 0


def _cmd_forge(args: argparse.Namespace) -> int:
    mission = build_interactive_mission(
        args.mission,
        seed=args.seed,
        ratio=args.ratio,
        dim=args.dim,
        val_shots=args.val_shots,
        test_shots=args.test_shots,
    )
    compiler = PinForgeCompiler(use_live_arxiv=not args.no_arxiv)
    report = compiler.forge(
        mission,
        n_generations=args.generations,
        pop_size=args.pop_size,
        seed=args.seed,
    )
    out_path = Path(args.out).expanduser() if args.out else None
    if out_path is not None:
        report.save(out_path)
    payload = report.to_dict()
    verified = report.verify()
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0 if verified else 1

    s = payload["summary"]
    w_test = payload["winner_test"]
    print(f"PinForge v{__version__} | mission={payload['mission_name']} | seed={payload['seed']}")
    print(
        f"  inspirations:    {s['n_inspirations']} ({s['inspiration_mode']})\n"
        f"  rejected clones: {s['total_rejected_ortho_clones']} | "
        f"cache skips: {s['total_cache_hits_skipped']} | "
        f"infeasible: {s['total_infeasible_dead_ends']}\n"
        f"  pareto frontier: {s['pareto_frontier_size']} | "
        f"overall eRank: {s['overall_e_rank']} (MP upper: {s['overall_mp_upper']})\n"
        f"  single-shot test invariant: {s['single_shot_test_invariant']} "
        f"({s['test_eval_calls']} calls)\n"
        f"  winner: {s['winner_id']} ({payload['winner_spec']['mechanism_family']})\n"
        f"  test {payload['primary_metric']}: {w_test['primary']:.6g} "
        f"(vs best baseline {s['best_baseline_id']}: {s['best_baseline_test_primary']:.6g}, "
        f"beat={s['beat_best_baseline_test']})"
    )
    for bid, sig in payload["significance_vs_baselines"].items():
        print(f"  sig vs {bid}: p={_fmt_p(sig.get('p_value'))}")
    print(f"  merkle_root: {payload['merkle_root']}")
    print(f"  crypto_verify: {'VALID' if verified else 'FAILED'}")
    if out_path is not None:
        print(f"  saved: {out_path}")
    return 0 if verified else 1


def _cmd_verify_qec(args: argparse.Namespace) -> int:
    res = run_qec_head_to_head(
        distance=args.distance,
        p=args.p,
        shots=args.shots,
        seed=args.seed,
        task=args.task,
        include_naive_bp=not args.skip_naive_bp,
        backend=args.backend,
        turbo_fastpath=args.turbo,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(
        f"PinForge Live Google Stim QEC Verification\n"
        f"  task={res['task']} | d={res['distance']} | rounds={res['rounds']} | "
        f"p={res['p']} | shots={res['shots']} | seed={res['seed']}\n"
        f"  stim={res['stim_version']} | pymatching={res['pymatching_version']} | "
        f"detectors={res['num_detectors']} | errors={res['num_hypergraph_errors']} | "
        f"hyperedge_3+={res['hyperedge_3plus_fraction']:.1%}"
    )
    if not res["decomposable"]:
        pf = res["pinforge_cavity_mwpm"]
        print(
            f"  PyMatching: unsupported (non-decomposable hypergraph)\n"
            f"  raw_no_decoder:      LER={res['raw_error_rate_no_decoder']:.5f}\n"
            f"  PinForge-CavityOSD:  LER={pf['ler']:.5f} ({pf['errors']}/{pf['shots']}) "
            f"| {pf['latency_us_per_shot']:.1f} us/shot | conv={pf['bp_convergence_rate']:.4f}"
        )
        return 0

    mw = res["pymatching_mwpm"]
    co = res["pymatching_corr"]
    nbp = res.get("naive_bp_mwpm")
    pf = res["pinforge_cavity_mwpm"]
    def _row(label: str, stats_d: dict[str, Any]) -> str:
        return (
            f"  {label:<22} {stats_d['ler']:>10.5f} {stats_d['errors']:>9d} "
            f"{stats_d['latency_us_per_shot']:>10.2f}"
        )

    print(f"\n  {'Decoder':<22} {'LER':>10} {'Errors':>9} {'us/shot':>10}")
    print(f"  {'-' * 54}")
    print(_row("PyMatching MWPM", mw))
    print(_row("PyMatching CorrMWPM", co))
    if nbp is not None:
        print(_row("Naive-BP-MWPM", nbp))
    print(_row("PinForge-CavityMWPM", pf))

    vm = res["vs_pymatching_mwpm"]
    vc = res["vs_pymatching_corr"]
    print(
        f"\n  vs MWPM:     {-vm['rel_ler_reduction_pct']:+6.2f}% LER | "
        f"McNemar p={_fmt_p(vm['mcnemar']['p_value'])} "
        f"(fixed={vm['mcnemar']['n10_fixed']}, broken={vm['mcnemar']['n01_broken']})\n"
        f"  vs CorrMWPM: {-vc['rel_ler_reduction_pct']:+6.2f}% LER | "
        f"McNemar p={_fmt_p(vc['mcnemar']['p_value'])} "
        f"(fixed={vc['mcnemar']['n10_fixed']}, broken={vc['mcnemar']['n01_broken']})"
    )
    if "vs_naive_bp_mwpm" in res:
        vn = res["vs_naive_bp_mwpm"]
        print(
            f"  vs Naive-BP: {-vn['rel_ler_reduction_pct']:+6.2f}% LER | "
            f"McNemar p={_fmt_p(vn['mcnemar']['p_value'])} "
            f"(fixed={vn['mcnemar']['n10_fixed']}, broken={vn['mcnemar']['n01_broken']})"
        )
    print(
        f"  BP convergence: {pf['bp_convergence_rate']:.4f} | "
        f"params: {res['params_source']} | backend: {pf['backend']} ({pf['n_threads']} threads)"
    )
    return 0


def _cmd_verify_gross(args: argparse.Namespace) -> int:
    if args.noise_model == "circuit":
        from pinforge.missions.qldpc_circuit import run_live_bb_circuit_verification

        res = run_live_bb_circuit_verification(
            code_name=args.code,
            p=args.p,
            shots=args.shots,
            rounds=args.rounds,
            schedule=args.schedule,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(res, indent=2))
            return 0
        pf = res["pinforge_cavity_cpp"]
        nv = res["noiseless_verification"]
        print(
            f"PinForge Live IBM Bivariate Bicycle Circuit-Level Verification\n"
            f"  code={res['label']} ({res['code']}) | model=circuit "
            f"(R={res['rounds']}, sector={res['sector']}) | schedule={res['schedule_name']} "
            f"| p={res['p']} | shots={res['shots']} | seed={res['seed']}\n"
            f"  DEM={res['n_det']}x{res['n_err']} | k={res['n_obs']} | "
            f"noiseless_flips={nv['noiseless_detector_flips']}/{nv['noiseless_observable_flips']}\n"
            f"  PinForge-Cavity (PFv13-Fast): block p_L={pf['block_error_rate']:.5f} "
            f"({pf['errors']}/{pf['shots']}) | exact_syn={pf['exact_syndrome_rate']:.4f} | "
            f"bp_conv={pf['bp_convergence_rate']:.4f} | {pf['latency_us_per_shot']:.1f} us/shot"
        )
        return 0

    from pinforge.missions.qldpc_gross import run_live_gross_code_comparison

    res = run_live_gross_code_comparison(
        code_name=args.code,
        p=args.p,
        shots=args.shots,
        seed=args.seed,
        noise_model=args.noise_model,
        rounds=args.rounds,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    ci = res["code_info"]
    unc = res["uncorrected"]
    nb = res["naive_bp_cpp"]
    pf = res["pinforge_cavity_cpp"]
    vs_nb = res["vs_naive_bp_cpp"]
    print(
        f"PinForge Live IBM Bivariate Bicycle qLDPC Verification\n"
        f"  code={ci['label']} ({res['code']}) | model={res['noise_model']} "
        f"(R={res['rounds']}) | p={res['p']} | shots={res['shots']} | seed={res['seed']}\n"
        f"  CSS check: H_X H_Z^T nnz={ci['algebra_verified']['hx_hz_comm_nnz']} | "
        f"k={ci['k']} | check_weight={ci['check_weight']} | qubit_degree={ci['qubit_degree']}\n"
        f"  PyMatching: unsupported ({ci['pymatching_error']})"
    )
    print(f"\n  {'Decoder':<26} {'Block p_L':>10} {'Errors':>8} {'Per-Q':>9} {'8T us':>8} {'1T us':>8}")
    print(f"  {'-' * 74}")
    print(
        f"  {'Uncorrected':<26} {unc['block_error_rate']:>10.5f} {unc['errors']:>8d} "
        f"{unc['per_logical_qubit_error_rate']:>9.5f} {'-':>8} {'-':>8}"
    )
    nb_1t = f"{nb['latency_us_per_shot_1t']:.2f}" if "latency_us_per_shot_1t" in nb else "-"
    pf_1t = f"{pf['latency_us_per_shot_1t']:.2f}" if "latency_us_per_shot_1t" in pf else "-"
    print(
        f"  {'Naive BP (C++17)':<26} {nb['block_error_rate']:>10.5f} {nb['errors']:>8d} "
        f"{nb['per_logical_qubit_error_rate']:>9.5f} {nb['latency_us_per_shot']:>8.2f} {nb_1t:>8}"
    )
    print(
        f"  {'PinForge-Cavity (C++17)':<26} {pf['block_error_rate']:>10.5f} {pf['errors']:>8d} "
        f"{pf['per_logical_qubit_error_rate']:>9.5f} {pf['latency_us_per_shot']:>8.2f} {pf_1t:>8}"
    )
    print(
        f"\n  vs Naive BP C++17: {-vs_nb['rel_ler_reduction_pct']:+6.2f}% block error | "
        f"McNemar p={_fmt_p(vs_nb['mcnemar']['p_value'])} "
        f"(fixed={vs_nb['mcnemar']['n10_fixed']}, broken={vs_nb['mcnemar']['n01_broken']})\n"
        f"  BP convergence: {pf['bp_convergence_rate']:.4f} | "
        f"OSD-CS fallback: {pf['osd_fallback_fraction']:.4f} | backend: {pf['backend']}"
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from pinforge.live_index import CompressedVectorIndex, default_index_path

    ratio = 16 if args.index == "16x" else 32
    idx_path = default_index_path(ratio)
    if not idx_path.is_file():
        payload = {
            "available": False,
            "reason": "index_not_built",
            "index": args.index,
            "index_filename": idx_path.name,
            "message": (
                f"Local compressed index '{idx_path.name}' is not built on this machine. "
                "Run CompressedVectorIndex.build_from_antigravity_db() to create it locally."
            ),
        }
        print(json.dumps(payload, indent=2) if args.json else payload["message"])
        return 1

    try:
        idx = CompressedVectorIndex.load(idx_path, ratio=ratio)
        res = idx.search(args.query, top_k=args.top_k)
        st = idx.stats()
        res["available"] = True
        res["index"] = args.index
        res["n_vectors"] = st["n_vectors"]
        res["bytes_per_vec"] = st["bytes_per_vec"]
        res["packed_vectors_mb"] = st.get("packed_vectors_mb")
        res["compression_ratio_vs_active_fp32"] = st.get("compression_ratio_vs_active_fp32")
        res["scoring_backend"] = st.get("scoring_backend")
    except Exception as exc:
        err = {
            "available": False,
            "reason": f"search_error:{type(exc).__name__}",
            "message": f"Failed to run local semantic search ({type(exc).__name__}).",
        }
        print(json.dumps(err, indent=2) if args.json else err["message"])
        return 1

    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(
        f"PinForge Live {args.index} Compressed Search ({res['n_vectors']:,} vectors, "
        f"{res['packed_vectors_mb']} MB packed, {res['bytes_per_vec']} B/vec)\n"
        f"  query: {res['query']!r}\n"
        f"  index_search_ms: {res['index_search_ms']:.3f} ms | "
        f"embed_ms: {res['embed_ms']:.1f} ms | backend: {res['scoring_backend']}"
    )
    for hit in res["hits"]:
        proj = f" [{hit['project']}]" if hit.get("project") else ""
        print(f"\n  #{hit['rank']} score={hit['score']:.4f}{proj}")
        print(f"    {hit['snippet']}")
    return 0


def _cmd_verify_quant(args: argparse.Namespace) -> int:
    from pinforge.missions.vector_quant import run_live_quant_comparison

    res = run_live_quant_comparison(
        ratio=args.ratio,
        n_vectors=args.n_vectors,
        seed=args.seed,
        dim=args.dim,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(
        f"PinForge Live Vector/KV Compression Verification\n"
        f"  dataset={res['dataset']} | dim={res['dim']} | ratio={res['ratio']}x | "
        f"budget={res['budget_bytes']} B/vec (raw {res['raw_bytes_per_vec']} B) | "
        f"corpus={res['n_corpus']} | queries={res['n_queries']} | seed={res['seed']}"
    )
    print(
        f"\n  {'Method':<22} {'R@10':>8} {'R@1':>8} {'Cosine':>8} {'IP_MSE':>11} "
        f"{'B/vec':>6} {'Qry(ms)':>8} {'p(R@10)':>10}"
    )
    print(f"  {'-' * 88}")
    for row in res["results"]:
        p_str = _fmt_p(row.get("wilcoxon_p_r10_vs_winner")) if row["method"] != "pinforge_quasiquant" else "-"
        print(
            f"  {row['method']:<22} {row['recall_at_10']:>8.4f} {row['recall_at_1']:>8.4f} "
            f"{row['mean_cosine']:>8.5f} {row['ip_mse']:>11.6f} "
            f"{row['bytes_per_vec']:>6d} {row['query_ms']:>8.1f} {p_str:>10}"
        )
    return 0


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_file():
        err = {"valid": False, "reasons": ["file_not_found"]}
        print(json.dumps(err, indent=2) if args.json else f"INVALID: file not found: {path}")
        return 1
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        err = {"valid": False, "reasons": [f"json_error:{type(exc).__name__}"]}
        print(json.dumps(err, indent=2) if args.json else f"INVALID: failed to parse JSON ({exc})")
        return 1
    report = verify_ledger_report(data)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "VALID" if report["valid"] else "INVALID"
        print(f"{status}: {path}")
        if report.get("merkle_root"):
            print(f"  merkle_root:    {report['merkle_root']}")
        if report.get("payload_sha256"):
            print(f"  payload_sha256: {report['payload_sha256']}")
        if report.get("reasons"):
            print(f"  reasons:        {', '.join(report['reasons'])}")
    return 0 if report["valid"] else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from pinforge.server import serve

    serve(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pinforge",
        description="PinForge v1.6.0: Autonomous cross-silo R&D compiler and verifier.",
    )
    parser.add_argument("--version", action="version", version=f"pinforge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_m = sub.add_parser("missions", help="List available missions and live dependency status.")
    p_m.add_argument("--json", action="store_true")
    p_m.set_defaults(func=_cmd_missions)

    p_f = sub.add_parser("forge", help="Run the 4-stage PinForgeCompiler and emit a sealed report.")
    p_f.add_argument("--mission", choices=("stim_qec", "vector_quant", "rosenbrock"), required=True)
    p_f.add_argument("--generations", type=int, default=4)
    p_f.add_argument("--pop-size", type=int, default=6)
    p_f.add_argument("--seed", type=int, default=20261222)
    p_f.add_argument("--ratio", type=int, choices=(8, 16, 32), default=16)
    p_f.add_argument("--dim", type=int, choices=(128, 256, 512), default=256)
    p_f.add_argument("--val-shots", type=int, default=2000)
    p_f.add_argument("--test-shots", type=int, default=4000)
    p_f.add_argument("--out", type=str, default=None)
    p_f.add_argument("--no-arxiv", action="store_true")
    p_f.add_argument("--json", action="store_true")
    p_f.set_defaults(func=_cmd_forge)

    p_q = sub.add_parser("verify-qec", help="Run live head-to-head on Google Stim + PyMatching.")
    p_q.add_argument("--distance", type=int, choices=(3, 5, 7, 9), default=5)
    p_q.add_argument("--p", type=float, default=0.005)
    p_q.add_argument("--shots", type=int, default=10_000)
    p_q.add_argument("--seed", type=int, default=20261222)
    p_q.add_argument("--task", type=str, default="surface_code:rotated_memory_x")
    p_q.add_argument("--backend", choices=("auto", "cpp", "numba"), default="auto")
    p_q.add_argument("--turbo", action="store_true", help="Enable C++17 lazy-epoch turbo fastpath.")
    p_q.add_argument("--skip-naive-bp", action="store_true")
    p_q.add_argument("--json", action="store_true")
    p_q.set_defaults(func=_cmd_verify_qec)

    p_g = sub.add_parser(
        "verify-gross",
        help="Run live native C++17 decoding on IBM Nature 2024 BB qLDPC codes.",
    )
    p_g.add_argument(
        "--code",
        choices=("bb_72", "bb_90", "bb_108", "gross_144", "two_gross_288"),
        default="gross_144",
    )
    p_g.add_argument("--p", type=float, default=0.03)
    p_g.add_argument("--shots", type=int, default=3000)
    p_g.add_argument("--seed", type=int, default=20261222)
    p_g.add_argument(
        "--noise-model",
        choices=("code_capacity", "phenomenological", "circuit"),
        default="code_capacity",
    )
    p_g.add_argument("--rounds", type=int, default=6)
    p_g.add_argument(
        "--schedule",
        choices=("seamforge-v03-opt", "ibm-bravyi", "legacy-v15", "block"),
        default="seamforge-v03-opt",
        help="Depth-7 BB CNOT schedule for --noise-model circuit (use legacy-v15 for v1.5 receipts).",
    )
    p_g.add_argument("--json", action="store_true")
    p_g.set_defaults(func=_cmd_verify_gross)

    p_sr = sub.add_parser(
        "search",
        help="Run live compressed semantic search over the local 16x/32x .pfidx index.",
    )
    p_sr.add_argument("query", type=str)
    p_sr.add_argument("--top-k", type=int, default=8)
    p_sr.add_argument("--index", choices=("16x", "32x"), default="16x")
    p_sr.add_argument("--json", action="store_true")
    p_sr.set_defaults(func=_cmd_search)

    p_vq = sub.add_parser("verify-quant", help="Run live 8x/16x/32x vector compression head-to-head.")
    p_vq.add_argument("--ratio", type=int, choices=(8, 16, 32), default=16)
    p_vq.add_argument("--n-vectors", type=int, default=4000)
    p_vq.add_argument("--dim", type=int, choices=(128, 256, 512, 1024), default=256)
    p_vq.add_argument("--seed", type=int, default=20261222)
    p_vq.add_argument("--json", action="store_true")
    p_vq.set_defaults(func=_cmd_verify_quant)

    p_vl = sub.add_parser("verify-ledger", help="Verify Ed25519 + RFC 6962 Merkle integrity of a ledger.")
    p_vl.add_argument("path", type=str)
    p_vl.add_argument("--json", action="store_true")
    p_vl.set_defaults(func=_cmd_verify_ledger)

    p_s = sub.add_parser("serve", help="Launch the live PinForge Studio web server.")
    p_s.add_argument("--host", type=str, default="127.0.0.1")
    p_s.add_argument("--port", type=int, default=8767)
    p_s.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
