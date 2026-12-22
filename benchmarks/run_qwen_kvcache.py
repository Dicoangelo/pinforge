#!/usr/bin/env python3
"""Run and Ed25519-seal PinForge Mission #2 real production benchmarks.

1. Real Qwen/Qwen2.5-1.5B live KV-cache compression across all 28 GQA layers
   (4x/4-bit, 8x/2-bit, 16x/1-bit vs FP16 oracle, uniform_per_token,
   kivi_per_channel_k, and pinforge_raw_fwht_lm ablation) + 20-prompt
   Needle-in-a-Haystack 6-digit passkey retrieval (4x and 8x).
2. Live 16x compressed semantic search index over antigravity_vec.db (strictly
   SHA-256[:16] filtered, saved locally under ~/.local/share/pinforge/ with 0o600,
   emitting strictly anonymized structural and latency stats into the sealed JSON).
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
from pinforge.live_index import CompressedVectorIndex, default_index_path  # noqa: E402
from pinforge.missions.qwen_kvcache import (  # noqa: E402
    DEFAULT_MODEL_ID,
    METHODS_ORDERED,
    run_qwen_kvcache_benchmark,
)
from pinforge.missions.vector_quant import default_antigravity_db_path  # noqa: E402


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _print_summary(payload: dict[str, Any]) -> None:
    kv = payload["qwen_kvcache"]
    fp16 = kv["fp16_oracle"]
    print(
        f"\n=== Qwen2.5-1.5B Live KV-Cache Summary "
        f"(layers={kv['model']['num_hidden_layers']}, "
        f"kv_heads={kv['model']['num_key_value_heads']}, "
        f"head_dim={kv['model']['head_dim']}, "
        f"FP16 PPL={fp16['ppl']:.4f}, "
        f"mean prefill={fp16['mean_prefill_tokens']:.1f} tok) ==="
    )
    print(
        f"Layer 0 K static DC mean-energy frac: "
        f"{kv['diagnostics']['k_layer0_mean_energy_frac']:.4f} "
        f"(median across 28 layers: {kv['diagnostics']['k_layer_mean_energy_median']:.4f})"
    )
    for lbl, block in kv["perplexity_and_kl"].items():
        print(f"\n[{lbl}]")
        print(
            f"  {'Method':24s} {'bpd':>6s} {'Ratio':>6s} {'MB/doc':>7s} "
            f"{'PPL':>10s} {'dPPL':>10s} {'KL':>9s} {'Kcos':>7s} {'Vcos':>7s} {'p(KL_tok)':>10s}"
        )
        for m in METHODS_ORDERED:
            r = block[m]
            print(
                f"  {m:24s} {r['effective_bits_per_dim']:6.3f} "
                f"{r['compression_ratio_vs_fp16']:5.2f}x {r['mean_kv_mb_per_passage']:7.3f} "
                f"{r['ppl']:10.4f} {r['delta_ppl_vs_fp16']:+10.4f} {r['mean_kl_vs_fp16']:9.5f} "
                f"{r['mean_k_cosine']:7.4f} {r['mean_v_cosine']:7.4f} "
                f"{_fmt_p(r.get('vs_pinforge_wilcoxon_p_kl_tokens')):>10s}"
            )

    pk = kv["passkey_niah"]
    print(
        f"\n[Passkey NIAH | n={pk['n_prompts']} prompts, "
        f"FP16={pk['fp16_oracle']['exact_hits']}/{pk['n_prompts']} "
        f"({pk['fp16_oracle']['accuracy'] * 100:.1f}%)]"
    )
    for lbl, block in pk.items():
        if not isinstance(block, dict) or "pinforge_quasiquant_kv" not in block:
            continue
        print(f"  {lbl}:")
        for m in METHODS_ORDERED:
            e = block[m]
            p_mc = _fmt_p(e.get("vs_pinforge_mcnemar_p"))
            print(
                f"    {m:24s} {e['exact_hits']:2d}/{pk['n_prompts']} "
                f"({e['accuracy'] * 100:5.1f}%) p_mcnemar={p_mc}"
            )

    idx_stats = payload.get("live_vector_index_16x")
    if idx_stats:
        print("\n=== Live 16x Compressed Semantic Search Index (anonymized stats) ===")
        for k in (
            "n_vectors",
            "source_total_vectors",
            "excluded_filtered_count",
            "bytes_per_vec",
            "raw_active_mb",
            "raw_padded_mb",
            "packed_vectors_mb",
            "shared_model_kb",
            "index_file_mb",
            "compression_ratio_vs_active_fp32",
            "compression_ratio_vs_padded_fp32",
            "recall_at_10_vs_fp32",
            "recall_at_1_vs_fp32",
            "mean_cosine_sample_2k",
            "ip_mse_vs_fp32",
            "mean_query_ms",
            "p50_query_ms",
            "p95_query_ms",
            "mean_fp32_query_ms",
        ):
            if k in idx_stats:
                print(f"  {k}: {idx_stats[k]}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Ed25519-sealed Qwen2.5-1.5B KV-cache + live 16x index benchmark."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--n-passages", type=int, default=8)
    parser.add_argument("--n-passkey", type=int, default=20)
    parser.add_argument("--cont-tokens", type=int, default=64)
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument(
        "--index-ratios",
        type=str,
        default="16,32",
        help="Comma-separated ratios to build/measure (default: 16,32).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "qwen_kvcache_results.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    kv_res: dict[str, Any] | None = None
    if not args.skip_qwen:
        print("Running real Qwen2.5-1.5B KV-cache compression benchmark (offline MPS/CPU)...", flush=True)
        kv_res = run_qwen_kvcache_benchmark(
            model_id=args.model_id,
            bit_widths=(4, 2, 1),
            passkey_bit_widths=(4, 2),
            n_passages=args.n_passages,
            n_passkey=args.n_passkey,
            cont_tokens=args.cont_tokens,
            seed=args.seed,
            verbose=True,
        )

    idx_stats_map: dict[str, dict[str, Any]] = {}
    if not args.skip_index and default_antigravity_db_path().is_file():
        ratios = [int(x.strip()) for x in args.index_ratios.split(",") if x.strip()]
        for r in ratios:
            out_idx = default_index_path(r)
            if out_idx.is_file():
                print(f"\nLoading verified existing local {r}x index: {out_idx.name}...", flush=True)
                idx_obj = CompressedVectorIndex.load(out_idx)
                st = idx_obj.stats()
            else:
                print(f"\nBuilding live {r}x compressed index from antigravity_vec.db...", flush=True)
                idx_obj = CompressedVectorIndex.build_from_antigravity_db(ratio=r, seed=args.seed)
                idx_obj.save(out_idx)
                st = idx_obj.stats()
            # Keep strictly anonymized structural metrics (zero text, zero entity IDs, zero paths).
            idx_stats_map[f"{r}x"] = {
                k: v
                for k, v in st.items()
                if k
                not in {
                    "source_embedding_meta",
                }
            }
            idx_stats_map[f"{r}x"]["permissions_octal"] = oct(out_idx.stat().st_mode & 0o777)

    payload: dict[str, Any] = {
        "mission": "pinforge_mission_2_live_qwen_kvcache_and_index",
        "codec_name": "PinForge-QuasiQuant",
        "seed": int(args.seed),
        "qwen_kvcache": kv_res,
        "live_vector_index_16x": idx_stats_map.get("16x"),
        "live_vector_index_32x": idx_stats_map.get("32x"),
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }

    sealed = seal_ledger(payload, key_id="pinforge-qwen-kvcache-live")
    assert verify_ledger(sealed), "Sealed qwen_kvcache_results.json failed Ed25519/Merkle check"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    if kv_res is not None:
        _print_summary(payload)
    print(f"\nSealed results written to {out_path} ({out_path.stat().st_size:,} B)")
    print(f"Merkle root: {sealed['merkle_root']}")
    print(f"Total elapsed: {payload['total_elapsed_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
