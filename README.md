# PinForge v1.0.0

**Autonomous Cross-Silo R&D Compiler with Cryptographically Sealed Experiment Ledgers.**

PinForge runs a four-stage scientific evolution loop that mines disjoint-silo mechanisms from outside fields, actively rejects near-duplicate parameter tweaks, explores a curvature-repelled Pareto shell under strict feasibility gates, evaluates the validation winner **once** on unseen held-out data, and seals every ledger with pure-stdlib RFC 8032 **Ed25519** signatures and RFC 6962 **SHA-256 Merkle** roots.

Every claim below can be reproduced live on your own machine in under 30 seconds against unmodified Google `stim`, Google `pymatching`, and byte-matched `uint8` vector codecs.

---

## 30-Second Verification

```bash
git clone https://github.com/Dicoangelo/pinforge.git
cd pinforge
python3 -m pip install -e ".[qec,dev]"

# 1. Live Google Stim + PyMatching head-to-head (MWPM, CorrMWPM, Naive-BP, PinForge-CavityMWPM)
pinforge verify-qec --distance 5 --p 0.005 --shots 10000

# 2. Live 16x vector / KV-cache compression head-to-head (exact packed uint8 bytes)
pinforge verify-quant --ratio 16 --n-vectors 4000

# 3. Verify Ed25519 + RFC 6962 Merkle integrity of sealed benchmark receipts
pinforge verify-ledger benchmarks/stim_qec_results.json
pinforge verify-ledger benchmarks/vector_quant_results.json

# 4. Run the full 4-stage compiler on any mission and emit a sealed report
pinforge forge --mission rosenbrock --generations 4 --pop-size 6 --out ledger.pinforge.json

# 5. Launch the offline Black Amethyst Web Studio (100% stdlib HTTP, zero external CDNs)
pinforge serve --host 127.0.0.1 --port 8767
```

---

## Architecture: Four-Stage Evolution Loop

1. **AutoGenesis (Cross-Silo Seeding):** Mines disjoint-category, zero-author-overlap mechanism bridges from an optional local 3.26M-paper arXiv Parquet via DuckDB, with an automatic built-in catalog of verified cross-field arXiv papers for offline and CI runs.
2. **OrthoCascade (Anti-Groupthink Filtering):** Projects every candidate `(mechanism_family, params)` into standardized feature space, rejects near-duplicate tweaks (`|r| > 0.92`) in favor of orthogonal family jumps, and tracks effective spectral rank (`eRank`) against the Marchenko-Pastur upper edge.
3. **DeSitter-Search + PerelmanGate:** Splits each generation between a metastable exploitation basin and a curvature-repelled exploration shell, enforcing hard feasibility constraints before extracting the exact 2D Pareto frontier.
4. **HoloCode + Single-Shot Ed25519/Merkle Sealing:** Deduplicates every proposed configuration by canonical SHA-256 hash, enforces a single-shot evaluation invariant on the unseen `test` split, computes paired statistical significance (exact McNemar or two-sided Wilcoxon signed-rank), and signs the receipt with pure-stdlib RFC 8032 Ed25519 + RFC 6962 Merkle root.

> Post-quantum metadata fields (`pqc_reserved_alg: "ML-DSA-65"`, `pqc_pub_key_ref`, `pqc_sig`) are reserved as null schema slots only. No ML-DSA signing math is implemented.

---

## Mission #1: Google `Stim` Circuit-Level QEC

Evaluated in `benchmarks/stim_qec_results.json` (Ed25519 + RFC 6962 Merkle root `8ea9d9f82937d6470c3e925140cf6ead52e744d31e69b30fb63d64aacbe2e8d1`). Unmodified `stim 1.16.0` `surface_code:rotated_memory_x` circuits (`rounds = d`, uniform circuit-level depolarizing noise `p`), exact shared `detection_events` and `observable_flips` arrays across all decoders.

Validation (`20,000` shots/cell on `d in {3, 5}, p = 0.005`, `seed = 1001`) selected `relay_20_s088_d020` (`mean_ler = 0.011925`; `n_legs=20, leg0_iters=20, leg_iters=16, max_solutions=3, scale=0.88, damping=0.20, gamma=[-0.30, 0.75], dirty_eps=0.10, llr_clip=30.0`). Test evaluated once on **1,200,000 strictly unseen shots** (`100,000` shots/cell across 12 `(d, p)` cells, `seed = 20261222`). Degree 3+ hyperedges retained by PinForge and discarded by decomposed MWPM: `d=3: 51.13%`, `d=5: 65.57%`, `d=7: 69.30%`.

**Pooled 1,200,000-Shot Tally (`PinForge-CavityMWPM` `0.010728`):**

| Baseline | Pooled LER | PinForge Win/Loss | Pooled LER Cut | Suppression | Discordant (`fixed / broken`) | Exact McNemar `p` |
| --- | ---: | :---: | ---: | ---: | :---: | ---: |
| Google `PyMatching 2.4.0` MWPM | `0.015250` | **12 / 12 wins** | **-29.7%** | `1.42x` | `8,776 / 3,350` (`+5,426`) | `< 1e-300` |
| `Naive-BP-MWPM` | `0.014265` | **12 / 12 wins** | **-24.8%** | `1.33x` | `7,764 / 3,520` (`+4,244`) | `< 1e-300` |
| Google `PyMatching 2.4.0` CorrMWPM (`enable_correlations=True`) | `0.012117` | **12 / 12 lower** (`10/12` `p < 0.05`) | **-11.5%** | `1.13x` | `3,457 / 1,791` (`+1,666`) | `6.71e-119` |

| Cell | MWPM LER (us) | CorrMWPM LER (us) | Naive-BP LER (us) | **PinForge LER (us)** | Conv% | vs MWPM (`p`) | vs Corr (`p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d=3, p=0.002` | `0.00318` (0.11) | `0.00346` (0.29) | `0.00324` (47.5) | **`0.00265`** (2.0) | 100.00% | **-16.7%** (`6.83e-05`) | **-23.4%** (`9.30e-10`) |
| `d=3, p=0.003` | `0.00736` (0.17) | `0.00737` (0.46) | `0.00710` (55.7) | **`0.00599`** (2.7) | 99.99% | **-18.6%** (`5.03e-13`) | **-18.7%** (`7.86e-16`) |
| `d=3, p=0.005` | `0.01885` (0.31) | `0.01858` (0.84) | `0.02023` (66.7) | **`0.01530`** (11.4) | 99.98% | **-18.8%** (`1.34e-31`) | **-17.7%** (`1.79e-33`) |
| `d=3, p=0.007` | `0.03584` (0.55) | `0.03445` (1.24) | `0.03914` (65.2) | **`0.03023`** (9.0) | 99.97% | **-15.7%** (`1.13e-43`) | **-12.2%** (`6.05e-32`) |
| `d=5, p=0.002` | `0.00093` (0.78) | `0.00060` (2.05) | `0.00079` (192.7) | **`0.00042`** (71.5) | 99.65% | **-54.8%** (`8.63e-09`) | **-30.0%** (`6.43e-03`) |
| `d=5, p=0.003` | `0.00406` (1.08) | `0.00270` (3.10) | `0.00341` (151.9) | **`0.00237`** (144.1) | 99.09% | **-41.6%** (`2.01e-24`) | **-12.2%** (`4.33e-03`) |
| `d=5, p=0.005` | `0.01603` (1.83) | `0.01215` (4.88) | `0.01492` (172.2) | **`0.01109`** (318.2) | 97.34% | **-30.8%** (`4.99e-48`) | **-8.7%** (`2.12e-06`) |
| `d=5, p=0.007` | `0.03976` (2.91) | `0.03145` (7.21) | `0.03723` (160.8) | **`0.02843`** (541.6) | 94.67% | **-28.5%** (`1.12e-101`) | **-9.6%** (`9.82e-16`) |
| `d=7, p=0.002` | `0.00024` (1.88) | `0.00010` (5.31) | `0.00019` (439.3) | **`0.00006`** (760.4) | 98.70% | **-75.0%** (`2.77e-04`) | **-40.0%** (`1.25e-01`) |
| `d=7, p=0.003` | `0.00167` (3.32) | `0.00071` (8.55) | `0.00117` (521.5) | **`0.00061`** (1568.4) | 96.35% | **-63.5%** (`2.22e-19`) | **-14.1%** (`6.39e-02`) |
| `d=7, p=0.005` | `0.01285` (6.04) | `0.00703` (16.66) | `0.00973` (460.5) | **`0.00643`** (3672.1) | 85.72% | **-50.0%** (`8.97e-94`) | **-8.5%** (`2.18e-05`) |
| `d=7, p=0.007` | `0.04223` (10.03) | `0.02680` (27.95) | `0.03403` (447.6) | **`0.02516`** (6308.6) | 67.28% | **-40.4%** (`1.12e-200`) | **-6.1%** (`2.34e-16`) |

**Distance Suppression Factor (`Lambda = LER(d) / LER(d+2)` at `p = 0.002`):**

- `Lambda(d=3 -> 5)`: MWPM `3.42x`, CorrMWPM `5.77x`, PinForge **`6.31x`**
- `Lambda(d=5 -> 7)`: MWPM `3.88x`, CorrMWPM `6.00x`, PinForge **`7.00x`**

**Out-of-Task Generalization Checks:**

- `surface_code:rotated_memory_z` (`d=5, p=0.005, 20k` shots): MWPM `0.01385`, CorrMWPM `0.01035`, PinForge **`0.00935`** (**-32.5%** vs MWPM `p = 7.59e-11`, `142/52`; **-9.7%** vs CorrMWPM `p = 0.0519`, `58/38`).
- `color_code:memory_xyz` (`d=5, p=0.003, 10k` shots, `decomposable = False`, hyperedge degrees `1..8`): PyMatching raises `ValueError` on undecomposable hyperedges; raw no-decoder observable flip rate is `0.17390`, and PinForge `cavity_relay_osd` decodes directly to **`0.01260`** (`conv = 0.9746`, `260.0 us/shot`).

### Honest Disclosures (Mission #1)

- **Speed-vs-accuracy Pareto:** Single-thread C++ `PyMatching` MWPM (`0.11-10.03 us/shot`) and CorrMWPM (`0.29-27.95 us/shot`) are substantially faster than multi-core Numba `PinForge-CavityMWPM` (`2.0-11.4 us` at `d=3`, `71.5-541.6 us` at `d=5`, `760.4-6308.6 us` at `d=7`). `Naive-BP-MWPM` ran at `47.5-521.5 us/shot` using Numba parallel BP plus multi-process `PyMatching` reweighting.
- **High-noise `d=7` convergence:** BP convergence remains `>= 94.67%` across all `d=3, 5` cells and `>= 96.35%` at `d=7, p <= 0.003`, falling to `85.72%` (`d=7, p=0.005`) and `67.28%` (`d=7, p=0.007`), where `PinForge-CavityMWPM` falls back cleanly to `CorrMWPM` while still achieving significant overall LER reductions (`-8.5%` and `-6.1%` vs CorrMWPM, `p <= 2.18e-05`).

---

## Mission #2: 8x / 16x / 32x Vector & KV-Cache Compression

Evaluated in `benchmarks/vector_quant_results.json` (Ed25519 + RFC 6962 Merkle root `4b3ae7377ccd72f462d87478daaa1de250dc2a4191e93e96f49013043e7d1408`). All codecs pack every per-vector scale, norm, zero-point, and code index literally into `(N, budget_bytes)` `uint8` buffers before scoring. `PinForge-QuasiQuant` is evolved strictly on `val` and evaluated once on `1,000` unseen test queries per cell (`alpha = 0.05`, two-sided paired Wilcoxon signed-rank).

**Aggregate Win/Loss Tally (9 dataset-ratio cells x 4 baselines):**

| Baseline | Recall@10 (Win/Loss) | IP_MSE (Win/Loss) |
| --- | :---: | :---: |
| `sq_uniform` | **9W / 0L** | **9W / 0L** |
| `pca_sq8` | **9W / 0L** | **9W / 0L** |
| `pq_kmeans` | **9W / 0L** | **9W / 0L** |
| `jl_proj` | **9W / 0L** | **9W / 0L** |
| **Total** | **36 / 36 wins** | **36 / 36 wins** |

Max `p = 8.21e-20` on Recall@10 and max `p = 3.46e-164` on IP_MSE across all 36 baseline comparisons.

| Dataset | Ratio (B/vec) | PinForge R@10 | PinForge IP_MSE | `pca_sq8` R@10 | `pq_kmeans` R@10 | `sq_uniform` R@10 | `jl_proj` R@10 | Zero-Train R@10 | Max `p(R@10)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_kv_1024d` | 8x (512B) | **0.9938** | **0.000001** | 0.9651 | 0.9305 | 0.8895 | 0.8315 | 0.9839 | `3.34e-50` |
| `synthetic_kv_1024d` | 16x (256B) | **0.9779** | **0.000009** | 0.9613 | 0.8901 | 0.2598 | 0.7707 | 0.9440 | `8.21e-20` |
| `synthetic_kv_1024d` | 32x (128B) | **0.9735** | **0.000020** | 0.9557 | 0.8395 | 0.6776 | 0.6877 | 0.8868 | `9.98e-21` |
| `antigravity_raw_1024d` | 8x (512B) | **0.9930** | **0.000000** | 0.9763 | 0.9343 | 0.9272 | 0.7080 | 0.9639 | `1.87e-26` |
| `antigravity_raw_1024d` | 16x (256B) | **0.9814** | **0.000002** | 0.9457 | 0.8231 | 0.7164 | 0.6175 | 0.8865 | `2.62e-51` |
| `antigravity_raw_1024d` | 32x (128B) | **0.9243** | **0.000054** | 0.7860 | 0.6818 | 0.7147 | 0.4778 | 0.7964 | `1.53e-116` |
| `antigravity_dense_384d` | 8x (192B) | **0.9638** | **0.000010** | 0.8817 | 0.9295 | 0.9046 | 0.5556 | 0.9333 | `8.25e-38` |
| `antigravity_dense_384d` | 16x (96B) | **0.9006** | **0.000125** | 0.7102 | 0.8266 | 0.7053 | 0.4271 | 0.8351 | `1.10e-65` |
| `antigravity_dense_384d` | 32x (48B) | **0.7763** | **0.000492** | 0.4850 | 0.6848 | 0.7042 | 0.2787 | 0.6854 | `3.54e-44` |

### Honest Disclosures (Mission #2)

- **Source padding:** `antigravity_vec.db` `vec_index_meta` records `all-MiniLM-L6-v2` (384 active dimensions zero-padded in columns `384..1023`). `antigravity_dense_384d` slices strictly to `[:, :384]` with zero padding and reproduces all `12/12` Recall@10 and `12/12` IP_MSE wins.
- **Query latency Pareto:** `PinForge-QuasiQuant` (`42.9-285.9 ms`) is `18x-595x` faster than Python `pq_kmeans` LUT (`3,217.8-89,784.7 ms`), while pure NumPy `pca_sq8` (`8.3-26.2 ms`) and `jl_proj` (`5.6-24.0 ms`) are faster because they skip bit-unpacking and Walsh-Hadamard butterflies.
- **Shared model state:** All shared PCA basis, mean, and quantization metadata bytes are reported explicitly per cell inside `benchmarks/vector_quant_results.json`. The zero-training ablation (`pinforge_zero_train`, `0 B` shared model state) also beats `pq_kmeans` on `9/9` cells in Recall@10.
- **FWHT ablation:** `pinforge_quasiquant` beats `pinforge_no_fwht` in IP_MSE on `9/9` cells (`p <= 8.97e-46`) and in Recall@10 on `8/9` cells (`4/9` significant at `alpha = 0.05`; `antigravity_dense_384d` 32x is `0.7763` vs `0.7786`, `p = 0.7255`).

---

## Live Web Studio (`pinforge serve`)

PinForge ships a pure-stdlib HTTP server (`pinforge/server.py`) and zero-CDN Black Amethyst UI (`pinforge/static/index.html`) with four live interactive workspaces:

1. **Google Stim QEC Arena:** Sample fresh `stim` shots (`surface_code:rotated_memory_x`, `surface_code:rotated_memory_z`, or non-decomposable `color_code:memory_xyz`), compare `MWPM`, `CorrMWPM`, `Naive-BP-MWPM`, and `PinForge-CavityMWPM`, and inspect the sealed benchmark grid.
2. **Vector / KV Compression Arena:** Run live `8x / 16x / 32x` packed `uint8` benchmarks with paired Wilcoxon p-values and filter the sealed `36/36`-win table by dataset.
3. **Live R&D Compiler:** Execute the four-stage evolution loop live, inspect disjoint-silo arXiv inspirations, OrthoCascade clone rejections, Marchenko-Pastur `eRank`, and an interactive inline SVG 2D Pareto frontier.
4. **Cryptographic Ledger:** Inspect the Ed25519 + RFC 6962 Merkle receipt of any sealed benchmark or live run and click **Tamper 1 Byte & Re-Verify** to verify live refusal via `/api/verify-ledger`.

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `pinforge missions [--json]` | Show registered missions plus live `stim`, `pymatching`, `numba`, and arXiv Parquet status |
| `pinforge forge --mission <stim_qec\|vector_quant\|rosenbrock> --generations 4 --pop-size 6 --out ledger.pinforge.json` | Run full 4-stage compiler and emit a sealed report |
| `pinforge verify-qec [--distance 5 --p 0.005 --shots 10000 --seed 20261222 --task ...]` | Live head-to-head on unmodified Google `stim` + `pymatching` |
| `pinforge verify-quant [--ratio 16 --n-vectors 4000 --dim 256 --seed 20261222]` | Live byte-matched vector compression head-to-head |
| `pinforge verify-ledger <path>` | Verify Ed25519 + RFC 6962 Merkle integrity (exit `0` valid, `1` invalid/tampered) |
| `pinforge serve [--host 127.0.0.1 --port 8767]` | Start the live Web Studio |

---

## Testing & CI

```bash
ruff check .
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs Python 3.12 with `numpy`, `scipy`, `stim`, `pymatching`, `pytest`, and `ruff`, executing the full test suite (including live Google `Stim` + `PyMatching` checks) and CLI smoke tests on every push to `main`.

---

## License

MIT
