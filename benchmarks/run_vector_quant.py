#!/usr/bin/env python3
"""Run and Ed25519-seal PinForge Mission #2 (8x, 16x, 32x vector & KV-cache compression).

Evaluates strictly byte-matched packed uint8 codecs across:
1. synthetic_kv_1024d (100% public, reproducible on any machine / CI)
2. antigravity_raw_1024d (auto-detected live from ~/.agent-core/storage/antigravity_vec.db)
3. antigravity_dense_384d (auto-detected live unpadded [:, :384] active slice)

For every (dataset, ratio) cell, PinForgeCompiler evolves PinForge-QuasiQuant
strictly on split='val' (never seeing split='test'), then evaluates the evolved
winner, all 4 baselines (sq_uniform, pca_sq8, pq_kmeans, jl_proj), and 2 ablations
(pinforge_zero_train, pinforge_no_fwht) strictly ONCE on unseen held-out test queries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pinforge.compiler import CandidateSpec, PinForgeCompiler  # noqa: E402
from pinforge.crypto import seal_ledger, verify_ledger  # noqa: E402
from pinforge.missions.vector_quant import (  # noqa: E402
    QuantDataset,
    VectorQuantMission,
    default_antigravity_db_path,
    load_antigravity_dataset,
    make_synthetic_kv_dataset,
)


def _format_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _run_cell(
    dataset: QuantDataset,
    ratio: int,
    *,
    n_generations: int,
    pop_size: int,
    seed: int,
) -> dict[str, Any]:
    mission = VectorQuantMission(dataset=dataset, ratio=ratio, seed=seed, include_pq_baseline=True)
    compiler = PinForgeCompiler(use_live_arxiv=False, ortho_corr_threshold=0.92)
    report = compiler.forge(
        mission,
        n_generations=n_generations,
        pop_size=pop_size,
        seed=seed,
        val_seed=seed + 1001,
        test_seed=seed + 2002,
    )
    assert report.verify(), f"ForgeReport signature check failed for {mission.name}"

    winner_spec_dict = report.winner_spec
    winner_params = dict(winner_spec_dict.get("params", {}))
    winner_spec = CandidateSpec(
        candidate_id=str(winner_spec_dict["candidate_id"]),
        mechanism_family=str(winner_spec_dict["mechanism_family"]),
        params=winner_params,
        generation=int(winner_spec_dict.get("generation", 0)),
        parent_id=winner_spec_dict.get("parent_id"),
        inspiration_id=winner_spec_dict.get("inspiration_id"),
        origin=str(winner_spec_dict.get("origin", "evolved")),
    )
    # Re-evaluate winner and ablations on unseen test solely for paired ablation table
    # (winner_test and baselines_test themselves come verbatim from the sealed ForgeReport).
    ablation_zero = CandidateSpec(
        candidate_id="pinforge_zero_train",
        mechanism_family="quasiquant_zero_train",
        params={"fwht_rounds": 2, "lloyd_max_beta": 1.0, "unbiased_rescale": "mmse"},
    )
    ablation_no_fwht = CandidateSpec(
        candidate_id="pinforge_no_fwht",
        mechanism_family="quasiquant_no_fwht",
        params={
            "fwht_rounds": 0,
            "lloyd_max_beta": float(winner_params.get("lloyd_max_beta", 1.0)),
            "unbiased_rescale": str(winner_params.get("unbiased_rescale", "mmse")),
            "max_bit_width": int(winner_params.get("max_bit_width", 10)),
            "use_centering": bool(winner_params.get("use_centering", True)),
            "pre_norm": bool(winner_params.get("pre_norm", True)),
        },
    )
    zero_test = mission.evaluate(ablation_zero, split="test", seed=seed + 2002)
    no_fwht_test = mission.evaluate(ablation_no_fwht, split="test", seed=seed + 2002)
    winner_raw_for_abl = mission.evaluate(winner_spec, split="test", seed=seed + 2002).raw_outcomes

    methods: dict[str, dict[str, Any]] = {}
    for b_res in report.baselines_test:
        b_id = str(b_res["candidate_id"])
        sig = report.significance_vs_baselines[b_id]
        methods[b_id] = {
            **b_res["metrics"],
            "feasible": bool(b_res["feasible"]),
            "vs_winner_wilcoxon_p_r10": sig["wilcoxon_p_r10"],
            "vs_winner_wilcoxon_p_ip_mse": sig["wilcoxon_p_ip_mse"],
            "vs_winner_wilcoxon_p_cos": sig["wilcoxon_p_cos"],
            "winner_r10_delta_pts": round(sig["recall_at_10_delta"] * 100.0, 4),
            "ip_mse_ratio_base_over_winner": round(sig["ip_mse_ratio_base_over_winner"], 4),
            "winner_r1_fixed_n10": sig["r1_fixed_n10"],
            "winner_r1_broken_n01": sig["r1_broken_n01"],
        }

    for abl_id, abl_res in (
        ("pinforge_zero_train", zero_test),
        ("pinforge_no_fwht", no_fwht_test),
    ):
        sig = mission.pair_significance(winner_raw_for_abl, abl_res.raw_outcomes)
        methods[abl_id] = {
            **abl_res.to_dict()["metrics"],
            "feasible": abl_res.feasible,
            "vs_winner_wilcoxon_p_r10": sig["wilcoxon_p_r10"],
            "vs_winner_wilcoxon_p_ip_mse": sig["wilcoxon_p_ip_mse"],
            "vs_winner_wilcoxon_p_cos": sig["wilcoxon_p_cos"],
            "winner_r10_delta_pts": round(sig["recall_at_10_delta"] * 100.0, 4),
            "ip_mse_ratio_base_over_winner": round(sig["ip_mse_ratio_base_over_winner"], 4),
            "winner_r1_fixed_n10": sig["r1_fixed_n10"],
            "winner_r1_broken_n01": sig["r1_broken_n01"],
        }

    methods["pinforge_quasiquant"] = {
        **report.winner_test["metrics"],
        "feasible": bool(report.winner_test["feasible"]),
        "evolved_candidate_id": winner_spec.candidate_id,
        "mechanism_family": winner_spec.mechanism_family,
        "params": dict(winner_params),
    }

    return {
        "dataset": dataset.name,
        "source": dataset.source,
        "dim": dataset.dim,
        "ratio": ratio,
        "budget_bytes": mission.budget_bytes,
        "raw_bytes_per_vec": dataset.dim * 4,
        "n_train": int(len(dataset.X_train)),
        "n_val": int(len(dataset.X_val)),
        "n_test_queries": int(len(dataset.X_test)),
        "n_corpus": int(len(dataset.X_corpus)),
        "is_unit_norm": bool(dataset.is_unit_norm),
        "notes": dataset.notes,
        "forge_summary": {
            "winner_id": winner_spec.candidate_id,
            "mechanism_family": winner_spec.mechanism_family,
            "params": dict(winner_spec.params),
            "n_generations": n_generations,
            "pop_size": pop_size,
            "rejected_ortho_clones": report.summary.get("rejected_ortho_clones", 0),
            "infeasible_dead_ends": report.summary.get("infeasible_dead_ends", 0),
            "overall_e_rank": report.summary.get("overall_e_rank"),
            "merkle_root": report.merkle_root,
            "crypto_verified": bool(report.verify()),
            "forge_elapsed_s": round(float(report.elapsed_s), 3),
        },
        "methods": methods,
    }


def _print_cell_table(cell: dict[str, Any]) -> None:
    print(
        f"\n[{cell['dataset']} | {cell['ratio']}x | "
        f"{cell['budget_bytes']} B/vec (raw {cell['raw_bytes_per_vec']} B) | "
        f"corpus={cell['n_corpus']} queries={cell['n_test_queries']}]"
    )
    fs = cell["forge_summary"]
    print(
        f"  Evolved: {fs['mechanism_family']} ({fs['winner_id']}) params={fs['params']} "
        f"| ortho_rej={fs['rejected_ortho_clones']} | merkle={fs['merkle_root'][:16]}"
    )
    header = (
        f"  {'Method':21s} {'B/vec':>5s} {'R@10':>7s} {'R@1':>7s} {'Cosine':>8s} "
        f"{'IP_MSE':>10s} {'Enc_ms':>7s} {'Qry_ms':>7s} {'p(R@10)':>9s} {'p(MSE)':>9s}"
    )
    print(header)
    order = [
        "sq_uniform",
        "pca_sq8",
        "pq_kmeans",
        "jl_proj",
        "pinforge_zero_train",
        "pinforge_no_fwht",
        "pinforge_quasiquant",
    ]
    for name in order:
        m = cell["methods"].get(name)
        if m is None:
            continue
        p_r10 = "-" if "vs_winner_wilcoxon_p_r10" not in m else _format_p(m["vs_winner_wilcoxon_p_r10"])
        p_mse = (
            "-"
            if "vs_winner_wilcoxon_p_ip_mse" not in m
            else _format_p(m["vs_winner_wilcoxon_p_ip_mse"])
        )
        print(
            f"  {name:21s} {m['bytes_per_vec']:5d} {m['recall_at_10']:7.4f} {m['recall_at_1']:7.4f} "
            f"{m['mean_cosine']:8.5f} {m['ip_mse']:10.6f} {m['encode_ms']:7.1f} {m['query_ms']:7.1f} "
            f"{p_r10:>9s} {p_mse:>9s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PinForge Mission #2 vector quantization suite.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run with smaller splits.")
    parser.add_argument("--ratios", type=str, default="8,16,32", help="Comma-separated ratios.")
    parser.add_argument("--generations", type=int, default=4, help="PinForgeCompiler generations.")
    parser.add_argument("--pop-size", type=int, default=6, help="Population size per generation.")
    parser.add_argument("--seed", type=int, default=20261222, help="Deterministic RNG seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "vector_quant_results.json"),
        help="Path for Ed25519-sealed JSON output.",
    )
    args = parser.parse_args()

    ratios = [int(x.strip()) for x in args.ratios.split(",") if x.strip()]
    t_start = time.perf_counter()

    datasets: list[QuantDataset] = []
    if args.quick:
        datasets.append(
            make_synthetic_kv_dataset(
                seed=args.seed,
                n_train=1000,
                n_val=200,
                n_test=250,
                n_corpus=2000,
                dim=1024,
            )
        )
        ag_raw = load_antigravity_dataset(
            seed=args.seed, n_train=1000, n_val=200, n_test=250, n_corpus=2000, dense_only=False
        )
        ag_dense = load_antigravity_dataset(
            seed=args.seed, n_train=1000, n_val=200, n_test=250, n_corpus=2000, dense_only=True
        )
    else:
        datasets.append(
            make_synthetic_kv_dataset(
                seed=args.seed,
                n_train=4000,
                n_val=500,
                n_test=1000,
                n_corpus=10000,
                dim=1024,
            )
        )
        ag_raw = load_antigravity_dataset(
            seed=args.seed, n_train=5000, n_val=500, n_test=1000, n_corpus=20000, dense_only=False
        )
        ag_dense = load_antigravity_dataset(
            seed=args.seed, n_train=5000, n_val=500, n_test=1000, n_corpus=20000, dense_only=True
        )

    skipped_sources: list[str] = []
    if ag_raw is not None:
        datasets.append(ag_raw)
    else:
        skipped_sources.append(f"antigravity_raw_1024d (absent: {default_antigravity_db_path()})")
    if ag_dense is not None:
        datasets.append(ag_dense)
    else:
        skipped_sources.append(f"antigravity_dense_384d (absent: {default_antigravity_db_path()})")

    cells: list[dict[str, Any]] = []
    for ds_i, ds in enumerate(datasets):
        for r in ratios:
            cell = _run_cell(
                ds,
                r,
                n_generations=args.generations,
                pop_size=args.pop_size,
                seed=args.seed + ds_i * 100 + r,
            )
            cells.append(cell)
            _print_cell_table(cell)

    # Aggregate win-loss tally vs every standard baseline on Recall@10 and IP MSE.
    baselines = ("sq_uniform", "pca_sq8", "pq_kmeans", "jl_proj")
    tally: dict[str, dict[str, int]] = {
        b: {
            "r10_wins_sig": 0,
            "r10_losses_sig": 0,
            "r10_higher_mean": 0,
            "mse_wins_sig": 0,
            "mse_losses_sig": 0,
            "mse_lower_mean": 0,
            "total": 0,
        }
        for b in baselines
    }
    for cell in cells:
        w = cell["methods"]["pinforge_quasiquant"]
        for b in baselines:
            bm = cell["methods"][b]
            t = tally[b]
            t["total"] += 1
            if w["recall_at_10"] > bm["recall_at_10"]:
                t["r10_higher_mean"] += 1
            if bm["vs_winner_wilcoxon_p_r10"] < 0.05:
                if bm["winner_r10_delta_pts"] > 0:
                    t["r10_wins_sig"] += 1
                else:
                    t["r10_losses_sig"] += 1
            if w["ip_mse"] < bm["ip_mse"]:
                t["mse_lower_mean"] += 1
            if bm["vs_winner_wilcoxon_p_ip_mse"] < 0.05:
                if bm["ip_mse_ratio_base_over_winner"] > 1.0:
                    t["mse_wins_sig"] += 1
                else:
                    t["mse_losses_sig"] += 1

    payload: dict[str, Any] = {
        "mission": "pinforge_mission_2_vector_quant",
        "codec_name": "PinForge-QuasiQuant",
        "seed": args.seed,
        "ratios": ratios,
        "quick_mode": bool(args.quick),
        "n_generations": args.generations,
        "pop_size": args.pop_size,
        "skipped_sources": skipped_sources,
        "win_loss_tally_vs_baselines": tally,
        "cells": cells,
        "total_elapsed_s": round(time.perf_counter() - t_start, 3),
    }

    sealed = seal_ledger(payload, key_id="pinforge-vector-quant")
    assert verify_ledger(sealed), "Sealed vector_quant_results.json failed verification"
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    print(f"\nSealed results written to {out_path} ({out_path.stat().st_size:,} B)")
    print(f"Merkle root: {sealed['merkle_root']}")
    print(f"Total elapsed: {payload['total_elapsed_s']:.2f}s")
    print("Win/loss tally (alpha=0.05 Wilcoxon):")
    for b, t in tally.items():
        print(
            f"  vs {b:12s}: R@10 {t['r10_higher_mean']}/{t['total']} higher "
            f"(sig {t['r10_wins_sig']}W/{t['r10_losses_sig']}L) | "
            f"IP_MSE {t['mse_lower_mean']}/{t['total']} lower "
            f"(sig {t['mse_wins_sig']}W/{t['mse_losses_sig']}L)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
