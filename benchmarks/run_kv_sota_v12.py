#!/usr/bin/env python3
"""Run and Ed25519-seal PinForge v1.2 KV-Cache 2026 SOTA Benchmark Suite.

Evaluates 7 methods on identical frozen FP16 prefill caches across all 28 live
layers of Qwen/Qwen2.5-1.5B (offline MPS/CUDA/CPU):
  fp16_oracle, kivi_2024, kvquant_nuq_2024, qjl_2025,
  polar_hadamard_2025, pinforge_quasiquant_v12, pinforge_v12_qjl_hybrid

Suites:
  A: Official public Salesforce/wikitext wikitext-2-raw-v1 test split
     (16 x 640-tok windows = 2,048 continuation tokens, SHA-256 pinned)
  B: 4-Task RULER long-context suite (1,024-2,048 tok, 12 prompts/task = 48)
  C: Real quant/dequant latency (ms / 1,024 tok) and KV-cache RAM (MB vs FP16)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pinforge.crypto import seal_ledger, verify_ledger  # noqa: E402
from pinforge.missions.kv_sota_suite import (  # noqa: E402
    ALL_METHODS_WITH_ORACLE,
    DEFAULT_MODEL_ID,
    DEFAULT_WIKITEXT2_PARQUET,
    run_kv_sota_v12_benchmark,
)


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "-"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _print_report(payload: dict[str, Any]) -> None:
    res = payload["results"]
    sa = res["suite_a_wikitext2"]
    sb = res["suite_b_ruler"]
    sc = res["suite_c_profile"]

    print(
        f"\n=== PinForge v1.2 KV-Cache SOTA Suite ({res['model']['model_id']}, "
        f"{res['model']['num_hidden_layers']} layers, device={res['model']['device']}) ==="
    )
    print(f"WikiText-2 parquet SHA-256: {sa['source']['parquet_sha256']}")
    print(f"Token pool SHA-256:         {sa['windowing']['token_pool_sha256']}")
    print(
        f"FP16 oracle PPL: {sa['fp16_oracle']['ppl']:.4f} "
        f"({sa['windowing']['total_cont_tokens']} real WikiText-2 continuation tokens)"
    )

    for lbl, blk in sa["results_by_bit_width"].items():
        print(f"\n[Suite A - WikiText-2 @ {lbl}]")
        print(
            f"  {'Method':25s} {'bpd':>6s} {'Ratio':>6s} {'PPL':>9s} {'dPPL':>9s} "
            f"{'KL':>9s} {'Kbase':>6s} {'Keff':>6s} {'Vcos':>6s} "
            f"{'p(KL vs PF12)':>13s} {'p(KL vs Hyb)':>13s}"
        )
        for m in ALL_METHODS_WITH_ORACLE:
            r = blk[m]
            p_pf = _fmt_p(r.get("vs_pinforge_quasiquant_v12_wilcoxon", {}).get("p_kl_tokens"))
            p_hy = _fmt_p(r.get("vs_pinforge_v12_qjl_hybrid_wilcoxon", {}).get("p_kl_tokens"))
            print(
                f"  {m:25s} {r['effective_bits_per_dim']:6.3f} "
                f"{r['compression_ratio_vs_fp16']:5.2f}x {r['ppl']:9.4f} "
                f"{r['delta_ppl_vs_fp16']:+9.4f} {r['mean_kl_vs_fp16']:9.5f} "
                f"{r['mean_k_cosine_base']:6.4f} {r['mean_k_cosine_eff']:6.4f} "
                f"{r['mean_v_cosine']:6.4f} {p_pf:>13s} {p_hy:>13s}"
            )

    print(
        f"\n[Suite B - 4-Task RULER ({sb['total_prompts']} prompts, "
        f"{sb['min_prompt_tokens']}..{sb['max_prompt_tokens']} tok)]"
    )
    for lbl, blk in sb["results_by_bit_width"].items():
        print(f"  @ {lbl}:")
        print(
            f"    {'Method':25s} {'S-NIAH':>7s} {'MK-NIAH':>7s} {'VT':>7s} "
            f"{'FWE':>7s} {'AVG':>7s} {'p_mc(PF12)':>11s} {'p_mc(Hyb)':>11s}"
        )
        for m in ALL_METHODS_WITH_ORACLE:
            em = blk[m]
            pt = em["per_task"]
            p_pf = _fmt_p(em.get("vs_pinforge_quasiquant_v12_mcnemar", {}).get("overall", {}).get("p"))
            p_hy = _fmt_p(em.get("vs_pinforge_v12_qjl_hybrid_mcnemar", {}).get("overall", {}).get("p"))
            print(
                f"    {m:25s} "
                f"{pt['ruler_s_niah']['accuracy']*100:6.1f}% "
                f"{pt['ruler_mk_niah']['accuracy']*100:6.1f}% "
                f"{pt['ruler_vt']['accuracy']*100:6.1f}% "
                f"{pt['ruler_fwe']['accuracy']*100:6.1f}% "
                f"{em['overall_accuracy']*100:6.1f}% {p_pf:>11s} {p_hy:>11s}"
            )

    print(f"\n[Suite C - Latency & RAM Profile ({sc['context_tokens']} tok x {sc['num_layers']} layers)]")
    for lbl, rows in sc["by_bit_width"].items():
        print(f"  @ {lbl}:")
        for m in ALL_METHODS_WITH_ORACLE:
            rp = rows[m]
            print(
                f"    {m:25s} {rp['kv_ram_mb']:6.2f} MB ({rp['effective_bpd']:5.3f} bpd, "
                f"{rp['ratio_vs_fp16']:5.2f}x) q={rp['quant_ms']:6.2f}ms "
                f"dq={rp['dequant_ms']:6.2f}ms tot={rp['total_ms']:6.2f}ms"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run and Ed25519-seal PinForge v1.2 KV-Cache 2026 SOTA Benchmark Suite."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_WIKITEXT2_PARQUET))
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--n-wt2-windows", type=int, default=16)
    parser.add_argument("--wt2-prefill", type=int, default=512)
    parser.add_argument("--wt2-cont", type=int, default=128)
    parser.add_argument("--n-ruler-per-task", type=int, default=12)
    parser.add_argument("--ruler-haystack-tokens", type=int, default=1150)
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "kv_sota_v12_results.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = run_kv_sota_v12_benchmark(
        model_id=args.model_id,
        parquet_path=Path(args.parquet),
        n_wt2_windows=args.n_wt2_windows,
        wt2_prefill=args.wt2_prefill,
        wt2_cont=args.wt2_cont,
        n_ruler_per_task=args.n_ruler_per_task,
        ruler_haystack_tokens=args.ruler_haystack_tokens,
        seed=args.seed,
        verbose=True,
    )
    payload: dict[str, Any] = {
        "mission": "pinforge_v12_kvcache_2026_sota_suite",
        "codec_name": "PinForge-QuasiQuant-v1.2",
        "seed": int(args.seed),
        "results": results,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    sealed = seal_ledger(payload, key_id="pinforge-kv-sota-v12")
    assert verify_ledger(sealed), "Sealed kv_sota_v12_results.json failed Ed25519/Merkle verification"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    _print_report(payload)
    print(f"\nSealed results written to {out_path} ({out_path.stat().st_size:,} B)")
    print(f"Merkle root: {sealed['merkle_root']}")
    print(f"Total elapsed: {payload['total_elapsed_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
