"""Unified command-line interface for PinForge v1.0.0."""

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

_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"


def _package_version(pkg: str) -> str | None:
    try:
        import importlib.metadata as md

        return md.version(pkg)
    except Exception:
        return None


def _probe_environment() -> dict[str, Any]:
    stim_ver = _package_version("stim")
    pm_ver = _package_version("pymatching")
    numba_ver = _package_version("numba")
    qec_ready = bool(stim_ver and pm_ver)
    try:
        arxiv_ready = bool(ExteriorMechanismMiner().is_arxiv_available())
    except Exception:
        arxiv_ready = False

    return {
        "version": __version__,
        "stim_version": stim_ver,
        "pymatching_version": pm_ver,
        "numba_version": numba_ver,
        "qec_ready": qec_ready,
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

    d = int(distance)
    p_val = float(p)
    n_shots = int(shots)
    seed_i = int(seed)
    pf_params, params_source = load_verified_qec_winner_params()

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
            fallback_preds=corr_p,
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
        f"  stim:       {env['stim_version'] or 'missing'}\n"
        f"  pymatching: {env['pymatching_version'] or 'missing'}\n"
        f"  numba:      {env['numba_version'] or 'missing (NumPy fallback)'}\n"
        f"  arxiv_3.26m: {'ready' if env['arxiv_ready'] else 'offline (built-in catalog)'}"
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
        description="PinForge v1.0.0: Autonomous cross-silo R&D compiler and verifier.",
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
    p_q.add_argument("--distance", type=int, choices=(3, 5, 7), default=5)
    p_q.add_argument("--p", type=float, default=0.005)
    p_q.add_argument("--shots", type=int, default=10_000)
    p_q.add_argument("--seed", type=int, default=20261222)
    p_q.add_argument("--task", type=str, default="surface_code:rotated_memory_x")
    p_q.add_argument("--skip-naive-bp", action="store_true")
    p_q.add_argument("--json", action="store_true")
    p_q.set_defaults(func=_cmd_verify_qec)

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
