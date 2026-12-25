# PinForge v1.6.0

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25546559-a855f7?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=0d1117)](https://doi.org/10.5281/zenodo.25546559)
[![License: MIT](https://img.shields.io/badge/License-MIT-00d9ff?style=for-the-badge&labelColor=0d1117)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--6291--7311-A6CE39?style=for-the-badge&logo=orcid&logoColor=white&labelColor=0d1117)](https://orcid.org/0009-0001-6291-7311)
[![SeamForge v0.3.0](https://img.shields.io/badge/SeamForge-v0.3.0-a855f7?style=for-the-badge&logo=github&logoColor=white&labelColor=0d1117)](https://github.com/Dicoangelo/seamforge)
[![Horizon Issue #013](https://img.shields.io/badge/Horizon-Issue_%23013-00d9ff?style=for-the-badge&logo=rss&logoColor=white&labelColor=0d1117)](https://horizon.metaventionsai.com/horizon/2026-12-25-seamforge-v03-closing-formal-physical-seam)
[![Horizon Issue #011](https://img.shields.io/badge/Horizon-Issue_%23011-00d9ff?style=for-the-badge&logo=rss&logoColor=white&labelColor=0d1117)](https://horizon.metaventionsai.com/horizon/2026-12-22-cross-silo-compiler-qldpc-cavity-osd-dc-kv-cache)

**Autonomous Cross-Silo R&D Compiler with SeamForge v0.3.0 Lean-Verified Hook-Safe Depth-7 BB Schedule (`SEAMFORGE_V03_OPT`, `d_Z = d_X = 6/10/11`, `Pi_hook_TO = 0` on all 5 BB codes, `1.27x-5.90x` `p_L` reduction across 1,350,000 live shots under uniform depolarizing & SI1000 noise), Zero-Retuning IBM Two-Gross `[[288,12,18]]` Dominance (`7/1,500` vs `IBM RB5 158/1,500` = `-95.6%`, `3.45x` 1T / `17.0x` 8T), `[[144,12,12]]` Gross SOTA (`-44.1%` vs `BP+OSD-7`, `-43.2%` vs `RB5` at `10,000` shots), Live NVIDIA `A100-SXM4-40GB` Full Native `BF16` `Qwen2.5-7B-Instruct` (`4K-16K`, `10/10` 2-Bit Passkey NIAH), `101x` Apple MLX Metal Shader, and 12 Cryptographically Sealed Ledgers.**

PinForge runs a four-stage scientific evolution loop that mines disjoint-silo mechanisms from outside fields, rejects near-duplicate parameter tweaks, explores a curvature-repelled Pareto shell under strict feasibility gates, evaluates the validation winner **once** on unseen held-out data, and seals every receipt with pure-stdlib RFC 8032 **Ed25519** signatures and RFC 6962 **SHA-256 Merkle** roots.

Every claim below can be reproduced live on your own machine in seconds against unmodified Google `stim`, Google `pymatching`, Roffe `ldpc`, IBM `relay-bp`, native C++17 Bivariate Bicycle qLDPC matrices, and byte-packed `uint8` codecs.

### Preprint PDFs, Technical Dispatches & 7B/8B Colab Notebook

- **QEC 2026 SOTA Paper:** [`papers/pinforge_qec_sota.pdf`](papers/pinforge_qec_sota.pdf) (source: [`papers/pinforge_qec_sota.tex`](papers/pinforge_qec_sota.tex))
- **KV-Cache 2026 SOTA Paper:** [`papers/pinforge_kvcache_sota.pdf`](papers/pinforge_kvcache_sota.pdf) (source: [`papers/pinforge_kvcache_sota.tex`](papers/pinforge_kvcache_sota.tex))
- **One-Click Colab 7B/8B Scaling Notebook:** [`notebooks/pinforge_kvcache_7b_sota_colab.ipynb`](notebooks/pinforge_kvcache_7b_sota_colab.ipynb) (`Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`, `4K-16K` WikiText-2 across all 7 codecs)
- **The Convergence Horizon Issue #013:** [SeamForge v0.3: Closing MIT FormalGen, 1.35M-Shot qLDPC Hook Errors, and Automated Dimensional Discovery](https://horizon.metaventionsai.com/horizon/2026-12-25-seamforge-v03-closing-formal-physical-seam) (companion formal-to-physical compiler: [Dicoangelo/seamforge](https://github.com/Dicoangelo/seamforge))
- **The Convergence Horizon Issue #011:** [Compiling Across Silos: How One Autonomous Loop Beat qLDPC Decoders and 7B KV-Cache Quantizers in 24 Hours](https://horizon.metaventionsai.com/horizon/2026-12-22-cross-silo-compiler-qldpc-cavity-osd-dc-kv-cache)

---

## 30-Second Verification

```bash
git clone https://github.com/Dicoangelo/pinforge.git
cd pinforge
python3 -m pip install -e ".[qec,dev]"          # fast CI install
# python3 -m pip install -e ".[qec,sota,dev]"   # adds optional ldpc + relay-bp SOTA baselines

# 1. Live Google Stim + PyMatching head-to-head (C++17 Turbo, supporting d=3,5,7,9)
pinforge verify-qec --backend cpp --turbo --distance 5 --p 0.005 --shots 10000

# 2. Live IBM Nature 2024 Gross Code [[144,12,12]] decoding in < 1 second (100% C++17)
pinforge verify-gross --code gross_144 --p 0.03 --shots 3000
pinforge verify-gross --code bb_72 --noise-model circuit --schedule seamforge-v03-opt --p 0.003 --rounds 6 --shots 500

# 3. Live 16x vector / KV-cache compression head-to-head (exact packed uint8 bytes)
pinforge verify-quant --ratio 16 --n-vectors 4000

# 4. Live sub-10ms search over a locally built 16x/32x compressed .pfidx index
pinforge search "quantum error correction belief propagation" --top-k 8 --index 16x

# 5. Verify Ed25519 + RFC 6962 Merkle integrity of ALL 12 sealed benchmark receipts
pinforge verify-ledger benchmarks/stim_qec_results.json
pinforge verify-ledger benchmarks/qec_v11_turbo_results.json
pinforge verify-ledger benchmarks/qec_sota_v12_results.json
pinforge verify-ledger benchmarks/qec_v13_sota_results.json
pinforge verify-ledger benchmarks/qec_v14_prestige_results.json
pinforge verify-ledger benchmarks/qec_v15_two_gross_results.json
pinforge verify-ledger benchmarks/qwen_kvcache_results.json
pinforge verify-ledger benchmarks/kv_sota_v12_results.json
pinforge verify-ledger benchmarks/kv_v13_gpu_results.json
pinforge verify-ledger benchmarks/kv_v13_7b_colab_results.json
pinforge verify-ledger benchmarks/kv_v15_7b_bf16_a100_results.json
pinforge verify-ledger benchmarks/vector_quant_results.json

# 6. Run the full 4-stage compiler and emit a sealed report
pinforge forge --mission rosenbrock --generations 4 --pop-size 6 --out ledger.pinforge.json

# 7. Launch the offline 6-workspace Black Amethyst Web Studio (serves both PDFs via /papers/<name>)
pinforge serve --host 127.0.0.1 --port 8767
```

---

## What's New in v1.6.0: SeamForge v0.3.0 Hook-Safe Depth-7 BB Schedule (`d_Z = d_X = 6/10/11`)

An algebraic audit with [SeamForge v0.3.0](https://github.com/Dicoangelo/seamforge) (Lean-verified time-ordered hook predicate `Pi_hook_TO = 0`, documented in [The Convergence Horizon Issue #013](https://horizon.metaventionsai.com/horizon/2026-12-25-seamforge-v03-closing-formal-physical-seam)) found that PinForge's original v1.2-v1.5 depth-7 Bivariate Bicycle schedule `((2,4,6),(3,5,7),(5,3,1),(6,4,2))` suffered weight-2 hook distance collapse (`d_Z = d_X = 3 / 7 / 6` on `[[72,12,6]] / [[108,8,10]] / [[144,12,12]]`). PinForge v1.6.0 back-ports the hook-safe schedule registry into `pinforge/missions/qldpc_circuit.py` without breaking any prior receipts:

| Registry Name / CLI `--schedule` | Schedule `(tX_A, tX_B, tZ_B, tZ_A)` | `Pi_hook_TO = 0` (5 BB Codes) | Exact `d_Z = d_X` (`72 / 108 / 144`) | Role in v1.6.0 |
| --- | --- | --- | --- | --- |
| **`seamforge-v03-opt`** (`SEAMFORGE_V03_OPT_SCHEDULE`) | `((4,3,5),(6,7,2),(2,1,6),(3,4,5))` | **5/5 PASS** (zero mid-circuit idle) | **`6 / 10 / 11`** | **New `DEFAULT_DEPTH7_SCHEDULE`** |
| **`ibm-bravyi`** (`IBM_BRAVYI_NATURE2024_SCHEDULE`) | `((6,2,7),(4,3,5),(3,4,5),(1,6,2))` | **5/5 PASS** (zero mid-circuit idle) | `6 / 8 / 10` | Exact Bravyi et al. *Nature* 2024 baseline |
| **`legacy-v15`** (`LEGACY_V15_DEPTH7_SCHEDULE`) | `((2,4,6),(3,5,7),(5,3,1),(6,4,2))` | fails on `72 / 108 / 144` | `3 / 7 / 6` | Preserved verbatim for **Receipts #1-#12** (`12/12 VALID`) |
| **`block`** (`BLOCK_DEPTH7_SCHEDULE`) | `((2,6,7),(3,4,5),(3,4,5),(6,1,2))` | 5/5 PASS | `6 / 8 / 8` | Reference ablation schedule |

Across **1,350,000 live C++17 `PinForge-CavityOSD` (`PFv13-Fast`) shots** in a strictly identical synchronized measure-and-reset layout under both uniform circuit-level depolarizing noise and Gidney SI1000 superconducting noise, eliminating hook collapse cuts logical block error `p_L` by **`1.27x-5.90x`** relative to `LEGACY_V15_DEPTH7_SCHEDULE` (`1.28x-3.93x` for `SEAMFORGE_V03_OPT`, up to `5.90x` for `IBM_BRAVYI_NATURE2024` at `[[72,12,6]] p=0.001` uniform):

- **`[[72,12,6]] R=6`:** Uniform `p=0.001` (`30,000` shots) `59 -> 15` (**`3.93x`**, `p=2.51e-7`; Bravyi `10`, **`5.90x`**); Uniform `p=0.002` (`20,000` shots) `260 -> 130` (**`2.00x`**, `p=3.48e-11`); SI1000 `p=0.001` (`30,000` shots) `110 -> 44` (**`2.50x`**, `p=1.01e-7`); SI1000 `p=0.002` (`20,000` shots) `527 -> 387` (**`1.36x`**, `p=3.17e-6`).
- **`[[108,8,10]] R=10` (`25,000` shots/regime):** Uniform `p=0.003` `189 -> 115` (**`1.64x`**, `p=2.45e-5`; `1.27x` lower than Bravyi `146`, `p=0.062` n.s.); SI1000 `p=0.003` `915 -> 665` (**`1.38x`**, `p=1.79e-10`).
- **`[[144,12,12]] R=12` Gross Code:** Uniform `p=0.003` (`20,000` shots) `79 -> 49` (**`1.61x`**, `p=9.97e-3`); Uniform `p=0.004` (`15,000` shots) `594 -> 442` (**`1.34x`**, `p=1.73e-6`); SI1000 `p=0.003` (`20,000` shots) `565 -> 443` (**`1.28x`**, `p=1.11e-4`); SI1000 `p=0.002` (`20,000` shots) `27 -> 18` (`1.50x`, `p=0.232` n.s.).
- **Honest disclosure:** At finite `p`, `SEAMFORGE_V03_OPT` and `IBM_BRAVYI_NATURE2024` are statistically tied across all 10 regimes (`p >= 0.062`), while `SEAMFORGE_V03_OPT` strictly improves certified circuit distance on `[[108,8,10]]` (`10` vs `8`) and `[[144,12,12]]` (`11` vs `10`). All historical v1.2-v1.5 benchmark scripts default to `--schedule legacy-v15` so Receipts #1-#12 remain bit-for-bit reproducible.

---

## What's New in v1.5.0: Two-Gross `[[288,12,18]]` Generalization & A100 Full Native `BF16` 7B (`4K-16K`)

Receipts #11 (`benchmarks/qec_v15_two_gross_results.json`, Merkle `04d81a13...`, `9,500` unseen shots) and #12 (`benchmarks/kv_v15_7b_bf16_a100_results.json`, Merkle `58ff6b88...`, `NVIDIA A100-SXM4-40GB`) close both primary scaling objections:

| Extension | Key Verified Result | Receipt |
| --- | --- | --- |
| **IBM `[[288,12,18]]` Two-Gross (`576` qubits, `R=18`, `2,736 x 26,208`, zero retuning)** | At `p=0.004` (`n=1,500`): `PFv13-HQ` **`7/1,500` (`0.00467`, `100.0%` exact)** vs `IBM RB5`/`RB1` `158/1,500` (`88.9%` exact, **`-95.6%`**, `151` fixed / `0` broken, `p=7.01e-46`, **`3.45x` 1T / `17.0x` 8T** vs `RB5`) and `BP+LSD-0` `81/1,500` (**`-91.4%`, `p=2.04e-21`, `1.55x` 1T**); `PFv13-Fast` (`20/1,500`) runs **`7.04x` 1T (`36.1x` 8T)** vs `RB5` and **`31.4x` 1T** vs `OSD-7` probe (`4.03 s/shot`). At `p=0.005` (`n=500`): `PFv13-HQ` `64/500` vs `RB5 343/500` (**`-81.3%`**, `279` fixed / `0` broken, `p=2.06e-84`, `1.71x` 1T). Pooled 3,000 shots: **`-85.9%`** vs `RB5` (`434` fixed / `0` broken, `p=4.51e-131`). | `benchmarks/qec_v15_two_gross_results.json` |
| **IBM `[[108,8,10]]` (`216` qubits, `R=10`, `6,500` shots, zero retuning)** | At `p=0.004` (`n=3,000`): `PFv13-HQ` `97` (`52.9 ms`) beats `RB5 119` (`p=0.0115`, `1.23x` 1T), `OSD-7 120` (`p=0.0206`, `1.16x` 1T), `RB1 132`, `LSD-0 288`. At `p=0.005` (`n=1,500`): `PFv13-HQ` `214` and `PFv13-Fast` `258` (`41.4 ms`, `2.62x` vs `RB5`) both beat all four baselines. | `benchmarks/qec_v15_two_gross_results.json` |
| **Full Native `BF16` `Qwen2.5-7B-Instruct` on `NVIDIA A100-SXM4-40GB` (`4K-16K`, `weights_4bit_nf4=False`)** | Layer-0 K DC bias holds at **`99.78%`** without NF4. Fused Triton CUDA (`16,384 tok x 28L`, BF16): `packed_bytes_exact_match=True`, **`22.90 ms`** 4-bit (**`4.48x`** vs PyTorch CUDA) and **`24.10 ms`** 2-bit (**`1.96x`**, `7.69 ms` decode). Live native-BF16 `PinForgeKVCache` scales `4K -> 8K -> 16K` (`899.5 -> 121.0 MB`, **`7.44x`**, saving `776 MB` peak VRAM, `86.1%` BF16 tok/s at 16K) with **`5/5` (100%)** live Passkey NIAH at **both `4K` (`~3,773` tok) and `8K` (`~7,553` tok)** across BF16, 4-bit, and 2-bit. On `8,192`-tok native-BF16 `WikiText-2` (PPL `3.5799`), `PFv13` beats `KVQuant-1%-Sparse` at **both** bit widths with `8.5%-15.3%` less RAM: 4-bit KL **`0.00380` vs `0.00712`** (**`-46.6%`, `p=1.21e-05`**) and 2-bit PPL **`3.7226` vs `3.7738`** & KL **`0.11951` vs `0.12983`** (`p=0.476` n.s.; `-52.9%` vs `PolarQuant*`, `p=5.38e-17`). | `benchmarks/kv_v15_7b_bf16_a100_results.json` |

---

## What's New in v1.4 QEC Prestige Sweep

Receipt #10 (`benchmarks/qec_v14_prestige_results.json`, Merkle `f135ee2a...`, disjoint `base_seed=20261401`) expands the `[[144,12,12]]` Gross code evaluation to `10,000` shots/cell sub-threshold (`33,000` Z-sector shots across `p=0.002..0.005`) with Clopper-Pearson 95% CIs and WLS log-log fits, plus `2,000` coupled `X+Z` shots (`1,728 x 67,608`, `369,360` nnz) reaching non-zero failures at `p=0.003` and `0.004`:

| Suite | Key Verified Result | Exact Syn% |
| --- | --- | ---: |
| **`[[144,12,12]] R=12 Z` (`p=0.004`, `n=10,000`)** | `PFv13-HQ`: **`241` (`0.02410`, CP `[0.02118, 0.02730]`)** vs `BP+OSD-7 431` (**`-44.1%`, `p=6.35e-25`, `3.14x` 1T**), `IBM RB5 424` (**`-43.2%`, `p=8.41e-26`, `1.53x` 1T**), `RB1 465` (**`-48.2%`, `p=1.29e-34`**), `LSD-0 966` (**`-75.1%`, `p=2.37e-171`**); `PFv13-Fast` (`380`) also beats all four baselines (`7.33x` 1T vs `OSD-7`, `3.57x` vs `RB5`). Pooled sub-threshold (`30,000`): HQ `-42.5%` vs `OSD-7` (`p=3.29e-24`), `-42.4%` vs `RB5` (`p=4.91e-27`). | **`100.00%`** |
| **WLS Log-Log Scaling (`p=0.002..0.004`)** | `PFv13-HQ` `beta = 7.56 +/- 0.60` (`d_eff = 15.11`, `R^2 = 0.9962`); `PFv13-Fast` `7.35 +/- 0.50` (`R^2 = 0.9963`); `OSD-7` `8.61 +/- 0.54`; `RB5` `8.28 +/- 0.54`. (`2*beta > d=12` reflects the steep pre-asymptotic waterfall below the knee.) | **`100.00%`** |
| **Coupled `X+Z` `67,608`-Col (`p=0.003`, `n=1,000`)** | `HQ` **`1/1,000`** (`165.6 ms` 1T / `42.2 ms` 8T) and `Fast` **`1/1,000`** (`115.5 ms` 1T / `25.6 ms` 8T) vs `RB1 3/1,000` (`338.8 ms`, `p=0.625` n.s.), `LSD-0 126/1,000` (`1,750 ms`, `-99.2%`, `p=1.50e-36`), `OSD-7` 5-shot probe `14.65 s/shot` (`126.8x` 1T for `Fast`). | **`100.00%`** |
| **Coupled `X+Z` `67,608`-Col (`p=0.004`, `n=1,000`)** | `HQ` **`4/1,000` (`0.0040`, CP `[0.00109, 0.01021]`)** and `Fast` **`7/1,000`** vs `RB1 83/1,000` (**`-95.2%`, `p=6.78e-23`** for HQ; `-91.6%`, `p=5.36e-21`, `1.90x` 1T / `11.47x` 8T for Fast) and `LSD-0 517/1,000` (`-99.2%`, `p=7.46e-155`). `OSD-7` 5-shot probe: `4/5` errors at `19.62 s/shot` (`41.6x` 1T for Fast). | **`100.00%`** |

Honest notes: at `p=0.002` (10k deep floor, 1-2 errors/decoder), all McNemar differences are non-significant (`p >= 0.219`); at `p=0.003` Z-sector, HQ's `-24.2%` edge vs `OSD-7` is non-significant (`p=0.243`, `9.56x` 1T); at `p >= 0.004` Z-sector, HQ 1T is slower than `LSD-0` (`0.27x-0.32x`) and `RB1` (`0.71x-0.74x`); on `67k X+Z p=0.004`, HQ 1T is `0.98x` vs `RB1` (`5.85x` at 8T).

---

## What's New in v1.3.0

| Breakthrough | Key Verified Result | Sealed Receipt |
| --- | --- | --- |
| **QEC Unconditional SOTA Dominance (`PFv13-HQ`)** | On `[[144,12,12]] R=12 Z` (`p=0.004`, `5,000` unseen shots): **`p_L = 0.0260`** vs Roffe `BP+OSD-7 0.0456` (**`-43.0%`, `p = 3.86e-14`, `4.47x` faster 1T**) and vs IBM `RB5 0.0452` (**`-42.5%`, `p = 1.28e-15`, `2.40x` faster 1T**) with **`100.0%` exact syndrome satisfaction** (unscaled min-sum `scale=1.00` + sparse variable queue + adaptive OSD-CS) | `benchmarks/qec_v13_sota_results.json` |
| **Full Coupled `X+Z` `67,608`-Col Gross Code** | `1,728 x 67,608` (`369,360` nnz, `12` observables, `1,500` unseen shots across `p=0.001..0.003`): **`0 / 1,500` (`0.0000`) errors**, **`236x-687x` faster 1T than `BP+OSD-7` probe**, **`10.25x-12.66x` faster than `BP+LSD-0`**, **`2.30x-5.32x` faster than `RB1`**, **`100.0%` exact syndrome** | `benchmarks/qec_v13_sota_results.json` |
| **Drop-In Google `sinter 1.16.0` Plugin** | `PinForgeSinterDecoder(preset="hq"|"fast")` runs live inside `sinter.collect` (`surface_code:rotated_memory_x d=5`: `pinforge_fast 63/5000`, `pinforge hq 78/5000` vs `pymatching 91/5000`; `bb_72_r6_joint_xz`: `8/500` where `pymatching` raises `ValueError`) | `pinforge/sinter_decoder.py` |
| **Live 7B NVIDIA Tesla T4 + Fused Triton CUDA (`6.70x`)** | On live `Qwen/Qwen2.5-7B-Instruct` (NF4 weights, native BF16/FP16 KV caches): K-tiled zero-reshape Triton CUDA hits **`max_abs_diff=0.0`** & **`packed_bytes_exact_match=True`** in **`41.09 ms`** 4-bit (**`6.70x`** vs PyTorch CUDA) and **`42.92 ms`** 2-bit (**`2.67x`**, **`8.35 ms` decode** across `8,192 tok x 28L`); live 4K `PinForgeKVCache` drops KV **`227.45 -> 31.71 MB` (`7.17x`)** at `97%` of FP16 speed (`1.59` vs `1.64 tok/s`) with **`5/5` (100%)** live `2,933`-tok Passkey NIAH at **both** 4-bit and 2-bit; on 7B 4K `WikiText-2` (FP16 PPL `4.4409`), **`PFv13` beats `KVQuant-1%-Sparse` on 2-bit PPL (`4.9347` vs `5.2676`, `15.4%` less RAM) and 4-bit KL (`0.00781` vs `0.00886`, `p=0.0323`, `8.5%` less RAM)** | `benchmarks/kv_v13_7b_colab_results.json` |
| **`101x` MLX Metal Shader + Live 4K `PinForgeKVCache` (1.5B)** | `28L x 1,024 tok` quant+dequant: **`12.55 ms` 2-bit (`96.7x` live / `107.8x` vs `KVQuant-1%-Sparse` CPU)**, **`19.12 ms` 4-bit (`101.4x` live)**; live `model.generate(..., past_key_values=PinForgeKVCache)` at `4,096` tok uses **`15.85 MB` vs `113.72 MB` FP16 (`7.17x` real tensor bytes)** with **`5/5` 4-bit 4K Passkey NIAH** (honest `2/5` @2K and `3/5` @4K for 2-bit on 1.5B) | `benchmarks/kv_v13_gpu_results.json` |
| **Exact `KVQuant-1%-Sparse` (NeurIPS 2024) Comparison** | At `8x (2-bit)`: **`PFv13` leads 4-Task RULER (`36/48 = 75.0%` vs `33/48 = 68.8%`)** at `2.141 bpd` (`KVQuant-1%-Sparse` spends `+19.4%` more RAM at `2.555 bpd` and `108x` slower CPU codec), while `KVQuant-1%-Sparse` edges 512-tok `WikiText-2` PPL (`9.29` vs `9.56`, `KL 0.1025` vs `0.1173`). At `4x (4-bit)`: tied RULER (`40/48`), lower `PFv13` KL (`0.00521` vs `0.00596`) at `-0.415 bpd` | `benchmarks/kv_v13_gpu_results.json` |
| **Updated arXiv PDFs + Colab 7B/8B Notebook** | Both preprints in `papers/` rebuilt with v1.3 results (`GET /papers/<name>`), plus upgraded `notebooks/pinforge_kvcache_7b_sota_colab.ipynb` covering `PinForgeKVCache`, `KVQuant-1%-Sparse`, and optional Triton CUDA benchmarks | `papers/`, `notebooks/` |

### Drop-In 1-Liners (v1.4.0)

```python
# 1. Google Sinter QEC pipeline (surface codes or non-graphlike BB qLDPC)
import sinter
from pinforge import PinForgeSinterDecoder

stats = sinter.collect(
    tasks=tasks,
    decoders=["pinforge"],
    custom_decoders={"pinforge": PinForgeSinterDecoder(preset="hq")},
    max_shots=10_000,
)

# 2. Hugging Face GQA/MHA LLM generation with real uint8 bit-packed KV cache
from pinforge import PinForgeKVCache

cache = PinForgeKVCache(bits=2)  # or bits=4 for 5/5 4K NIAH on 1.5B
out = model.generate(input_ids, max_new_tokens=64, past_key_values=cache)
print(cache.memory_breakdown())
```

### v1.3.0 Sealed Arena Summaries

**`[[144,12,12]] R=12` Z-Sector (`936 x 8,784`, `5,000` unseen shots/cell, Merkle `d5a118f9...`):**

| `p` | Decoder | `err/5000` | `p_L` | `1T us/shot` | `8T us/shot` | Exact Syn% | `PFv13-HQ` vs Baseline (`p`, 1T speedup) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `0.003` | `ldpc_bp_osd7` | 24 | `0.0048` | 165,017 | - | 42.40% | `-25.0%` (`p=0.362`, **`14.19x`**) |
| `0.003` | `ldpc_bp_lsd0` | 52 | `0.0104` | 11,770 | - | 42.40% | `-65.4%` (`p=3.39e-6`) |
| `0.003` | `ibm_relay_bp_s1` | 19 | `0.0038` | 9,324 | - | 99.80% | `-5.3%` (`p=1.00`, `0.80x`) |
| `0.003` | `ibm_relay_bp_s5` | 17 | `0.0034` | 36,109 | - | 99.80% | `+5.9%` (`p=1.00`, **`3.11x`**) |
| `0.003` | `PFv13-Fast` | 25 | `0.0050` | **5,348** | **1,461** | **100.00%** | **`30.86x` vs OSD-7, `6.75x` vs RB5** |
| `0.003` | **`PFv13-HQ`** | **18** | **`0.0036`** | 11,625 | 2,674 | **100.00%** | winner |
| `0.004` | `ldpc_bp_osd7` | 228 | `0.0456` | 241,442 | - | 16.70% | **`-43.0%` (`p=3.86e-14`, `4.47x`)** |
| `0.004` | `ldpc_bp_lsd0` | 500 | `0.1000` | 24,786 | - | 16.70% | **`-74.0%` (`p=5.07e-94`)** |
| `0.004` | `ibm_relay_bp_s1` | 240 | `0.0480` | 55,298 | - | 96.56% | **`-45.8%` (`p=6.39e-19`, `1.02x`)** |
| `0.004` | `ibm_relay_bp_s5` | 226 | `0.0452` | 129,637 | - | 96.56% | **`-42.5%` (`p=1.28e-15`, `2.40x`)** |
| `0.004` | `PFv13-Fast` | 186 | `0.0372` | **30,145** | **6,595** | **100.00%** | **`8.01x` vs OSD-7, `4.30x` vs RB5** |
| `0.004` | **`PFv13-HQ`** | **130** | **`0.0260`** | 53,957 | 15,314 | **100.00%** | winner |

**Coupled `X+Z` `[[144,12,12]] R=12` (`1,728 x 67,608`, `369,360` nnz, `500` shots/cell):**

| `p` (`avg_wt`) | `OSD-7` 5-shot probe (1T) | `LSD-0` `p_L` (1T) | `RB1` `p_L` (1T) | **`PFv13-Fast` `p_L` (1T / 8T, ex%)** | 1T Speedup (`OSD7 / LSD0 / RB1`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.001` (`72.1`) | 0/5 (`9.31 s`) | `0.0000` (`171.5 ms`) | `0.0000` (`72.1 ms`) | **`0.0000`** (`13.6 ms` / `2.8 ms`, 100%) | **`687x / 12.66x / 5.32x`** |
| `0.002` (`139.6`) | 0/5 (`16.97 s`) | `0.0140` (`453.0 ms`) | `0.0000` (`101.6 ms`) | **`0.0000`** (`44.2 ms` / `9.2 ms`, 100%) | **`384x / 10.25x / 2.30x`** |
| `0.003` (`198.2`) | 0/5 (`20.43 s`) | `0.1200` (`998.9 ms`) | `0.0040` (`216.1 ms`) | **`0.0000`** (`86.6 ms` / `29.0 ms`, 100%) | **`236x / 11.53x / 2.49x`** |

**`KVQuant-1%-Sparse` Head-to-Head (`WT2` `2,048` cont tok, FP16 PPL `8.6536`; `RULER` `48` prompts, Merkle `54b4e984...`):**

| Regime | Method | Eff bpd | WT2 PPL | KL vs FP16 | RULER (48) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `4x (4-bit)` | `kvquant_1pct_sparse` | `4.557` | **`8.6601`** | `0.00596` | `40/48` (`83.3%`) | `2,387.6 ms` CPU codec |
| `4x (4-bit)` | **`pinforge_quasiquant_v13_gpu`** | **`4.141`** | `8.6932` | **`0.00521`** | **`40/48` (`83.3%`)** | **`19.12 ms` Metal (`101.4x` vs v1.2 CPU)** |
| `8x (2-bit)` | `kvquant_1pct_sparse` | `2.555` | **`9.2914`** | **`0.10250`** | `33/48` (`68.8%`) | `+19.4%` more RAM, `1,353.0 ms` CPU |
| `8x (2-bit)` | **`pinforge_quasiquant_v13_gpu`** | **`2.141`** | `9.5558` | `0.11730` | **`36/48` (`75.0%`)** | **`12.55 ms` Metal (`96.7x` vs v1.2 CPU, `107.8x` vs KVQ-1%)** |

---

## v1.2.0 Foundations Retained

| Breakthrough | Key Verified Result | Sealed Receipt |
| --- | --- | --- |
| **Full 12-Round Circuit-Level IBM Gross Code (vs `ldpc` & `relay-bp`)** | **`100.0%` exact syndrome satisfaction** across all `12,000` Gross `[[144,12,12]] R=12` shots (vs `RB1`/`RB5` `97.1%` at `p=0.004`); **`10.7x` faster 1T than `BP+OSD-7`**, **`4.74x` faster 1T than `RB5`**, **`2.03x` faster 1T than `RB1`**, **`1.15x` faster 1T than `BP+LSD-0`** at `p=0.004` (`30.2x` faster 1T than `OSD-7` at `p=0.001`); `+54.2%` lower block error than `LSD-0` (`p=1.44e-28`) | `benchmarks/qec_sota_v12_results.json` |
| **Official `WikiText-2` + 4-Task `RULER` (vs 6 Codecs)** | At `8x (2-bit)`: **`75.0%` RULER (`36/48`)** vs `KIVI` `35.4%` (`17/48`), `PolarQuant-Hadamard` `8.3%` (`4/48`), `KVQuant-NUQ` `8.3%` (`4/48`), `QJL` `0.0%` (`0/48`); **`PPL 9.56` (`KL 0.1173`)** vs `KIVI 12.81`, `PolarQuant 16.34`, `KVQuant-NUQ 54.11`, `QJL 18,979` (with honest `1-bit` PolarQuant WikiText-2 reversal + QJL hybrid ablation) | `benchmarks/kv_sota_v12_results.json` |
| **Two arXiv-Ready Preprints + Colab 7B/8B Notebook** | Compiled PDFs in `papers/` served 1-click from Studio (`GET /papers/<name>`), plus `notebooks/pinforge_kvcache_7b_sota_colab.ipynb` covering `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct` | `papers/`, `notebooks/` |
| **v1.1 Foundations Retained** | Native C++17 QEC Turbo (`d=3..9`, up to `25.4x` vs Numba, `0/7,000` diffs), `180k`-shot phenomenological IBM Gross (`0/40,000` err), `20/20` 2-bit Passkey NIAH, `0.908 ms` `16x` live index | `qec_v11_turbo_results.json`, `qwen_kvcache_results.json` |

---

## 2026 SOTA Arena #1: Full 12-Round Circuit-Level IBM Gross Code

Exact Bravyi et al. *Nature* 2024 depth-7 CNOT syndrome-extraction circuits (`pinforge/missions/qldpc_circuit.py`, verified noiseless `0/0` flips across 1,000 shots with `rank([H_Z; L_Z]) = rank(H_Z) + 12`) comparing `PinForge-CavityOSD v1.2` (`relay_bp_ensemble_osd_batch`: in-iteration disordered-memory Relay-BP + ensemble cavity LLR bitpacked `uint64_t` OSD-CS) against Roffe `ldpc 2.4.1` (`BP+OSD-7`, `BP+LSD-0`) and IBM `relay-bp 0.3.0` (`RB1`, `RB5`). Every decoder receives the identical `(H_circuit, prior_p, obs_matrix, detection_events, observable_flips)`.

Sealed in `benchmarks/qec_sota_v12_results.json` (Ed25519 + RFC 6962 Merkle root `3ef807c9e133ed63c565a4cde8936f3e4467f837f2388f596c7e0ec804fcc5bf`).

### IBM `[[144,12,12]]` Gross Code (`R=12` Circuit-Level Z-sector, `H=(936,8784)`, `3,000` shots/cell)

| `p` | `OSD-7` `p_L` (ex%, 1T us) | `LSD-0` `p_L` (1T us) | `RB1` `p_L` (ex%, 1T us) | `RB5` `p_L` (ex%, 1T us) | `PFv12` `p_L` (ex%, 1T / 8T us) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.001` | `0.0000` (92.5%, 15,696) | `0.0000` (1,711) | `0.0000` (100.0%, 975) | `0.0000` (100.0%, 5,281) | **`0.0000`** (100.0%, **520 / 118**) |
| `0.002` | `0.0000` (73.4%, 63,200) | `0.0000` (4,555) | `0.0000` (100.0%, 2,113) | `0.0000` (100.0%, 11,706) | **`0.0000`** (100.0%, **2,570 / 274**) |
| `0.003` | `0.0033` (44.6%, 154,454) | `0.0103` (8,595) | `0.0043` (99.8%, 8,309) | `0.0030` (99.8%, 23,956) | **`0.0043`** (100.0%, **6,775 / 1,403**) |
| `0.004` | `0.0373` (16.7%, 238,874) | `0.0930` (25,801) | `0.0427` (97.1%, 45,417) | `0.0387` (97.1%, 106,351) | **`0.0430`** (100.0%, **22,424 / 5,868**) |

- **Pooled `[[144,12,12]] R=12` (`12,000` shots):** beats `LSD-0` by **`+54.19%`** (`p = 1.44e-28`); statistically tied with `RB1` (`p = 1.00`), `RB5` (`p = 0.155`), and `OSD-7` (`p = 0.098`). At `p = 0.004`: **`10.65x`** faster 1T than `OSD-7`, **`4.74x`** faster 1T than `RB5`, **`2.03x`** faster 1T than `RB1`, **`1.15x`** faster 1T than `LSD-0` (`8T = 5,868 us`, `40.7x` vs `OSD-7`), and **`100.0%` exact syndrome satisfaction** (zero trapping-set failures vs 86 shots for `RB1`/`RB5`).
- **Pooled `[[72,12,6]] R=6` (`25,000` shots):** beats `OSD-7` (`+3.92%`, `p = 1.17e-2`), `LSD-0` (`+23.43%`, `p = 3.06e-64`), and `RB1` (`+10.00%`, `p = 3.75e-12`); tied with `RB5` (`p = 0.180`) while `3.99x` faster 1T at `p = 0.004` (`16.0x` 8T).
- **Coupled Joint `X+Z` DEM (`[[72,12,6]] R=6, p=0.003, 432x16,308, 200` shots):** `PFv12` **`0.0100`** (`1T = 17,068 us`, `8T = 5,357 us`, `100%` conv), tying `RB1` (`0.0100`, `22,777 us`) and beating `LSD-0` (`0.2050`, `89,764 us`, `p = 3.82e-11`); `OSD-7` 10-shot probe `702,556 us/shot`.
- **v1.2 Ablation (`[[72,12,6]] R=6, p=0.005, 2,000` shots):** in-iteration disordered memory + ensemble OSD-CS drops block error `0.2485 -> 0.2315` (`+6.84%`, `p = 1.02e-2`), cuts 1T latency `6,597 -> 3,645 us`, and lifts exact syndrome satisfaction `93.05% -> 100.00%`.
- **Honest surface-code note:** On 2D graph-like `surface_code:rotated_memory_x`, C++ `PyMatching` remains `100-600x` faster than all general qLDPC decoders (`PFv12` ties/beats `CorrMWPM` and `OSD-7` on `p_L` across `d=5, 7`).

---

## 2026 SOTA Arena #2: Official `WikiText-2` + 4-Task `RULER` (7 Codecs)

All 7 byte-packed codecs evaluated on live `Qwen2.5-1.5B` (28 GQA layers, FP16 `DynamicCache`, every FP16 header/scale/mean/std/codebook byte counted) over official `Salesforce/wikitext` `wikitext-2-raw-v1` test (`16` non-overlapping `1,024`-tok blocks, `2,048` continuation tokens, parquet SHA-256 `5f1bea06...`) and 4-task `RULER` (`48` prompts: `S-NIAH`, `MK-NIAH`, `VT`, `FWE`, `1,225..1,598` tokens).

Sealed in `benchmarks/kv_sota_v12_results.json` (Ed25519 + RFC 6962 Merkle root `cf5a795635cca9a6986e8c87a85fba8d8480e44199803498e3518a37f7b26ccc`).

### `8x (2-bit)` Headline Regime (`FP16 Oracle: PPL 8.65, RULER 40/48 = 83.3%`)

| Codec | Eff bpd | Ratio | WikiText-2 PPL | dPPL | KL vs FP16 | K_eff Cos | V Cos | RULER (48) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kivi_2024` | `2.156` | `7.42x` | `12.81` | `+4.16` | `0.43874` | `0.9391` | `0.8519` | `17/48` (`35.4%`) |
| `kvquant_nuq_2024`* | `2.157` | `7.42x` | `54.11` | `+45.45` | `1.86124` | `0.9735` | `0.9084` | `4/48` (`8.3%`) |
| `qjl_2025` | `2.219` | `7.21x` | `18,978.73` | `+18,970.08` | `7.67348` | `0.5385` | `0.8519` | `0/48` (`0.0%`) |
| `polar_hadamard_2025` | `2.125` | `7.53x` | `16.34` | `+7.69` | `0.68473` | `0.9405` | `0.9406` | `4/48` (`8.3%`) |
| **`pinforge_quasiquant_v12`** | **`2.141`** | **`7.47x`** | **`9.56`** | **`+0.90`** | **`0.11732`** | **`0.9726`** | **`0.9406`** | **`36/48` (`75.0%`)** |
| `pinforge_v12_qjl_hybrid` | `2.203` | `7.26x` | `12.77` | `+4.12` | `0.43494` | `0.8948` | `0.9406` | `19/48` (`39.6%`) |

- **`4x (4-bit)`:** `PFv12` achieves **`PPL 8.69` (`KL 0.00520`)** vs `KIVI 8.72` (`0.00795`, `p = 2.62e-74`), `QJL 8.93` (`0.05108`), `PolarQuant 13.97` (`0.51625`), `KVQuant-NUQ* 36.31` (`1.46237`), and ties `FP16`/`QJL`/`KIVI` on `RULER` (`40/48`, `40/48`, `41/48`, `p = 1.00`).
- **`16x (1-bit)` honest reversal:** `polar_hadamard_2025` outperforms `PFv12` on `WikiText-2` (`PPL 33.40 / KL 1.39768` vs `44.54 / 1.70082`, `p = 6.44e-33`), showing Hadamard-only polarity scales better at extreme 1-bit perplexity than per-channel DC centering.
- **Honest QJL hybrid ablation:** trading 1 Lloyd-Max bit for a 1-bit QJL residual sketch **hurt** `PFv12` at every bit-width (`2-bit RULER 39.6% vs 75.0%`, `KL 0.4349 vs 0.1173`), though `pinforge_v12_qjl_hybrid` decisively beats raw `qjl_2025` (`PPL 12.77 vs 18,979`, `RULER 39.6% vs 0.0%`).
- **Matched-budget `KVQuant-NUQ`* note:** evaluated without KVQuant's optional 1% FP16 sparse outlier reserve; Layer-0 Key DC energy is `99.95%`, so clamping extreme spikes drives degradation without centering.
- **Scaling to 7B/8B GPUs:** run [`notebooks/pinforge_kvcache_7b_sota_colab.ipynb`](notebooks/pinforge_kvcache_7b_sota_colab.ipynb) on Colab for `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct` (`4K-16K` WikiText-2, CUDA peak VRAM, `tok/s`).

---

## Architecture: Four-Stage Evolution Loop

1. **AutoGenesis (Cross-Silo Seeding):** Mines disjoint-category, zero-author-overlap mechanism bridges from an optional local 3.26M-paper arXiv Parquet via DuckDB, with an automatic built-in catalog of verified cross-field arXiv papers for offline and CI runs.
2. **OrthoCascade (Anti-Groupthink Filtering):** Projects every candidate `(mechanism_family, params)` into standardized feature space, rejects near-duplicate tweaks (`|r| > 0.92`) in favor of orthogonal family jumps, and tracks effective spectral rank (`eRank`) against the Marchenko-Pastur upper edge.
3. **DeSitter-Search + PerelmanGate:** Splits each generation between a metastable exploitation basin and a curvature-repelled exploration shell, enforcing hard feasibility constraints before extracting the exact 2D Pareto frontier.
4. **HoloCode + Single-Shot Ed25519/Merkle Sealing:** Deduplicates every proposed configuration by canonical SHA-256 hash, enforces a single-shot evaluation invariant on the unseen `test` split, computes paired statistical significance (exact McNemar or two-sided Wilcoxon signed-rank), and signs the receipt with pure-stdlib RFC 8032 Ed25519 + RFC 6962 Merkle root.

> Post-quantum metadata fields (`pqc_reserved_alg: "ML-DSA-65"`, `pqc_pub_key_ref`, `pqc_sig`) are reserved as null schema slots only. No ML-DSA signing math is implemented.

---

## Mission #1a: Google `Stim` Circuit-Level QEC (v1.0 Exact + v1.1 C++17 Turbo)

### v1.1.0 Native C++17 Turbo (`d=3..9`, `510,000` unseen shots)

Sealed in `benchmarks/qec_v11_turbo_results.json` (Ed25519 + RFC 6962 Merkle root `a6373d762c4be1efdab939f5a4952e933014469260cd1574c9f21a7df39f646a`). Pure C++17 kernel (`pinforge/native/cavity_core.cpp`, zero external dependencies, auto-compiled via `ctypes` with content-hashed caching).

- **Exact bit-for-bit parity vs v1.0 Numba (`mode=0`):** `0 / 5,000` diffs (`d=3, p=0.007`), `0 / 2,000` diffs (`d=5, p=0.005`), `1.58x-5.16x` faster.
- **Pooled `510,000`-shot result (`d=3,5,7` at `50k`/cell, `d=9` at `20k`/cell):** MWPM `0.00665`, CorrMWPM `0.00517`, PinForge Turbo **`0.00476`** (**-28.4%** vs MWPM, `p = 6.87e-94`; **-7.9%** vs CorrMWPM, `p = 2.78e-14`; `11/12` wins + `1` tie vs MWPM, `9/12` wins + `3/12` ties vs CorrMWPM).
- **Speedup vs v1.0 Numba:** Turbo `3.73x-12.41x` (geomean `7.72x`); Fast-L0 `4.87x-25.36x` (geomean `12.43x`; `d=7, p=0.005`: `3,672.1 us -> 144.8 us`).

| Cell | MWPM LER (1T us) | Corr LER (1T us) | Turbo LER (8T / 1T us) | FastL0 LER (8T us) | vs MWPM (`p`) | vs Corr (`p`) | vs v1.0 Numba (T / L0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d=3, p=0.002` | `0.00372` (0.09) | `0.00332` (0.25) | **`0.00284`** (0.40 / 1.67) | `0.00288` (0.33) | -23.7% (`2.30e-5`) | -14.5% (`1.06e-2`) | 5.0x / 6.0x |
| `d=3, p=0.003` | `0.00832` (0.13) | `0.00730` (0.36) | **`0.00632`** (0.73 / 3.27) | `0.00640` (0.56) | -24.0% (`1.09e-11`) | -13.4% (`4.49e-5`) | 3.7x / 4.9x |
| `d=3, p=0.005` | `0.01812` (0.21) | `0.01758` (0.62) | **`0.01624`** (1.34 / 5.94) | `0.01626` (0.91) | -10.4% (`7.81e-6`) | -7.6% (`1.73e-4`) | 8.5x / 12.5x |
| `d=5, p=0.002` | `0.00108` (0.63) | `0.00090` (1.81) | **`0.00080`** (10.90 / 49.32) | `0.00082` (6.37) | -25.9% (`7.04e-2`) | -11.1% (`3.32e-1`) | 6.6x / 11.2x |
| `d=5, p=0.003` | `0.00374` (1.00) | `0.00290` (2.78) | **`0.00266`** (18.30 / 90.95) | `0.00272` (13.09) | -28.9% (`5.82e-6`) | -8.3% (`6.52e-2`) | 7.9x / 11.0x |
| `d=5, p=0.005` | `0.01588` (1.87) | `0.01200` (5.01) | **`0.01124`** (42.61 / 211.15) | `0.01154` (26.08) | -29.2% (`1.39e-22`) | -6.3% (`1.67e-3`) | 7.5x / 12.2x |
| `d=7, p=0.002` | `0.00028` (2.05) | `0.00012` (5.56) | **`0.00010`** (66.70 / 346.03) | `0.00010` (34.68) | -64.3% (`1.17e-2`) | -16.7% (`1.00`) | 11.4x / 21.9x |
| `d=7, p=0.003` | `0.00164` (3.28) | `0.00108` (9.11) | **`0.00094`** (137.47 / 666.33) | `0.00104` (67.77) | -42.7% (`5.06e-5`) | -13.0% (`6.54e-2`) | 11.4x / 23.1x |
| `d=7, p=0.005` | `0.01136` (6.15) | `0.00614` (17.78) | **`0.00602`** (296.00 / 1397.85) | `0.00604` (144.80) | -47.0% (`4.82e-36`) | -2.0% (`2.38e-1`) | 12.4x / 25.4x |
| `d=9, p=0.002` | `0.00005` (4.36) | `0.00005` (13.00) | **`0.00005`** (278.51 / 1343.55) | `0.00005` (117.20) | 0.0% (`1.00`) | 0.0% (`1.00`) | n/a |
| `d=9, p=0.003` | `0.00060` (7.19) | `0.00020` (20.82) | **`0.00020`** (546.00 / 2852.21) | `0.00020` (235.64) | -66.7% (`7.81e-3`) | 0.0% (`1.00`) | n/a |
| `d=9, p=0.005` | `0.00865` (14.92) | `0.00330` (42.36) | **`0.00330`** (1109.38 / 5146.87) | `0.00330` (450.57) | -61.8% (`1.54e-17`) | 0.0% (`1.00`) | n/a |

### v1.0.0 Exact Full-Scale Grid (`1,200,000` unseen shots)

Sealed in `benchmarks/stim_qec_results.json` (Ed25519 + RFC 6962 Merkle root `8ea9d9f82937d6470c3e925140cf6ead52e744d31e69b30fb63d64aacbe2e8d1`). `12/12` wins vs `PyMatching` MWPM (**-29.7%** pooled, `p < 1e-300`), `12/12` wins vs `Naive-BP-MWPM` (**-24.8%**, `p < 1e-300`), and `12/12` lower (`10/12` `p < 0.05`) vs `CorrMWPM` (**-11.5%**, `p = 6.71e-119`). Also verified on `surface_code:rotated_memory_z` (`-32.5%` vs MWPM) and non-decomposable `color_code:memory_xyz` (`0.17390 -> 0.01260` via `cavity_relay_osd`).

---

## Mission #1b: IBM *Nature* 2024 Bivariate Bicycle qLDPC Gross Codes

Constructed in `pinforge/missions/qldpc_gross.py` (exact Bravyi et al. *Nature* 2024 Table 1 polynomials: `A = x^3 + y + y^2`, `B = y^3 + x + x^2`). Exact CSS invariants verified programmatically: `H_X H_Z^T = 0`, GF(2) ranks `30/30` (`[[72,12,6]]`) and `66/66` (`[[144,12,12]]`), `k = 12`, symplectic `L_X L_Z^T = I_12`. `PyMatching` rejects both codes with `ValueError: check_matrix must contain at most two ones per column, but column 0 has 3 ones.`

All `180,000` shots (`10,000`/cell) run 100% inside native C++17 Relay-BP + bitpacked `uint64_t` GF(2) OSD-CS (zero `PyMatching` calls):

| Code | Model | `p` | Phys / Raw Block | Naive BP C++17 `p_L` (8T us) | PinForge C++17 `p_L` (err/shots) | 8T / 1T us | vs Naive BP (`p`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `[[72,12,6]]` | CC | `0.01` | `0.5150 / 0.3464` | `0.0039` (0.23) | **`0.0003`** (3/10000) | 0.19 / 0.78 | -92.3% (`2.91e-11`) |
| `[[72,12,6]]` | CC | `0.03` | `0.8884 / 0.7257` | `0.1008` (1.63) | **`0.0180`** (180/10000) | 0.54 / 2.29 | -82.1% (`8.86e-242`) |
| `[[72,12,6]]` | CC | `0.05` | `0.9751 / 0.8906` | `0.2955` (3.93) | **`0.0844`** (844/10000) | 1.10 / 5.37 | -71.4% (`0`) |
| `[[72,12,6]]` | PH R=6 | `0.007` | raw `0.8334` | `0.0031` (5.51) | **`0.0007`** (7/10000) | 3.68 / 19.23 | -77.4% (`8.05e-7`) |
| `[[72,12,6]]` | PH R=6 | `0.010` | raw `0.9247` | `0.0077` (9.05) | **`0.0028`** (28/10000) | 5.48 / 25.96 | -63.6% (`5.38e-11`) |
| `[[144,12,12]]` | CC | `0.01` | `0.7648 / 0.5223` | `0.0036` (0.72) | **`0.0000`** (0/10000) | 0.61 / 2.52 | -100.0% (`2.91e-11`) |
| `[[144,12,12]]` | CC | `0.02` | `0.9455 / 0.7725` | `0.0134` (1.91) | **`0.0000`** (0/10000) | 0.93 / 4.54 | -100.0% (`9.18e-41`) |
| `[[144,12,12]]` | CC | `0.03` | `0.9876 / 0.8908` | `0.1040` (3.57) | **`0.0001`** (1/10000) | 1.31 / 6.88 | -99.9% (`3.40e-313`) |
| `[[144,12,12]]` | CC | `0.04` | `0.9972 / 0.9513` | `0.2510` (6.72) | **`0.0015`** (15/10000) | 2.13 / 14.21 | -99.4% (`0`) |
| `[[144,12,12]]` | CC | `0.05` | `0.9994 / 0.9747` | `0.3710` (13.13) | **`0.0047`** (47/10000) | 3.97 / 20.26 | -98.7% (`0`) |
| `[[144,12,12]]` | PH R=6 | `0.003` | raw `0.7388` | `0.0010` (7.37) | **`0.0000`** (0/10000) | 6.11 / 29.63 | -100.0% (`1.95e-3`) |
| `[[144,12,12]]` | PH R=6 | `0.005` | raw `0.8899` | `0.0010` (10.14) | **`0.0000`** (0/10000) | 8.32 / 41.02 | -100.0% (`1.95e-3`) |
| `[[144,12,12]]` | PH R=6 | `0.007` | raw `0.9539` | `0.0036` (15.33) | **`0.0000`** (0/10000) | 9.40 / 48.66 | -100.0% (`2.91e-11`) |
| `[[144,12,12]]` | PH R=6 | `0.010` | raw `0.9894` | `0.0078` (25.43) | **`0.0000`** (0/10000) | 12.83 / 67.37 | -100.0% (`6.62e-24`) |

### Honest Disclosures (Mission #1)

- **Latency parity:** Single-thread C++ `PyMatching` MWPM (`0.09-14.92 us/shot`) and CorrMWPM (`0.25-42.36 us/shot`) remain faster than PinForge surface-code decoding even with C++17 Turbo. Both 1-thread apples-to-apples and 8-thread wall-clock batch latencies are reported explicitly inside `benchmarks/qec_v11_turbo_results.json`.
- **Fallback transparency:** For Stim surface codes, `total_e2e_us` includes `CorrMWPM` fallback executed strictly on non-converged shots; IBM BB qLDPC executes zero `PyMatching` code.

---

## Mission #2a: Real `Qwen2.5-1.5B` 28-Layer KV-Cache Compression

Sealed in `benchmarks/qwen_kvcache_results.json` (Ed25519 + RFC 6962 Merkle root `341e0cedc6fc81a9a748193191f25e7879fa840c1c7e6790717c067b635c56e9`). Hooks directly into Hugging Face `DynamicCache` across all 28 GQA layers (`num_key_value_heads=2`, `head_dim=128`) using identical frozen FP16 prefill tensors and strictly byte-packed `uint8` payloads with every FP16 metadata header byte accounted (`8` diverse public technical passages, `512` continuation tokens total, `FP16 oracle PPL = 46.3404`, `Passkey NIAH = 20/20`).

| Regime | Method | Eff bpd | Ratio vs FP16 | PPL | dPPL | KL vs FP16 | K Cos | V Cos | Passkey NIAH |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4x_4bit` | `uniform_per_token` | 4.250 | 3.76x | 2930.10 | +2883.76 | 4.10101 | 0.9880 | 0.9921 | 0 / 20 |
| `4x_4bit` | `kivi_per_channel_k` | 4.155 | 3.85x | 46.69 | +0.35 | 0.00843 | 0.9970 | 0.9921 | 20 / 20 |
| `4x_4bit` | **`pinforge_quasiquant_kv`** | **4.140** | **3.86x** | **46.20** | **-0.14** | **0.00576** | **0.9975** | **0.9954** | **20 / 20** |
| `8x_2bit` | `uniform_per_token` | 2.250 | 7.11x | 9226.67 | +9180.33 | 5.21526 | 0.7977 | 0.8513 | 0 / 20 |
| `8x_2bit` | `kivi_per_channel_k` | 2.155 | 7.42x | 78.15 | +31.81 | 0.50050 | 0.9392 | 0.8513 | 16 / 20 |
| `8x_2bit` | **`pinforge_quasiquant_kv`** | **2.140** | **7.48x** | **52.78** | **+6.44** | **0.13644** | **0.9722** | **0.9406** | **20 / 20** |
| `16x_1bit` | `uniform_per_token` | 1.250 | 12.80x | 150337.13 | +150290.79 | 8.08666 | 0.4827 | 0.6433 | n/a |
| `16x_1bit` | `kivi_per_channel_k` | 1.155 | 13.85x | 165611.94 | +165565.60 | 8.20381 | 0.8123 | 0.6433 | n/a |
| `16x_1bit` | **`pinforge_quasiquant_kv`** | **1.140** | **14.03x** | **153.43** | **+107.09** | **1.10453** | **0.9121** | **0.7994** | n/a |

- At `8x (2-bit)`: **`3.67x` lower KL than KIVI** (`p = 9.12e-79` token Wilcoxon, `p = 0.00781` unanimous `8/8` passage wins), **`4.94x` smaller dPPL** (`p = 1.88e-13`), and **`20/20` (100%) Passkey NIAH** across depths `10/30/50/70/90%` (`601..822` tokens) vs KIVI `16/20` (80%) and Uniform `0/20` (`p = 1.91e-6`).
- Layer 0 Key DC energy fraction is `0.9995`: subtracting prompt-local per-channel FP16 `mu_K` (`2 B/head/ch`, half of KIVI's `4 B`) before `FWHT + Lloyd-Max + FP16 MMSE scale` (`2 B/head/tok`, half of min-max's `4 B`) yields strictly fewer bytes at every bit-width with zero external training.
- **Honest disclosure:** 1-bit `uniform_per_token` and `kivi_per_channel_k` use literal min-max `[lo, hi]`, which collapses under outlier extremes. Practical deployment regimes are `4x (4-bit)` and `8x (2-bit)`.

---

## Mission #2b: Vector Compression (`36/36` Wins) + Live `0.908 ms` `16x` Index

### Live Compressed Semantic Search Index (`pinforge/live_index.py`)

`CompressedVectorIndex` packs active `384`-d `all-MiniLM-L6-v2` embeddings with an exact SHA-256[:16] exclusion filter (`1,603` excluded, **`28,187` clean vectors** retained) into a self-contained `0o600` `.pfidx` archive stored locally outside git (`~/.local/share/pinforge/`). Only anonymized structural stats appear in `benchmarks/qwen_kvcache_results.json`:

| Index | B/vec | Packed Vectors | Ratio (Active / Padded) | R@10 vs FP32 | Mean Search (Numba LUT256) | Mean Search (Pure NumPy) | FP32 Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `antigravity_16x.pfidx` | `96 B` | **`2.58 MB`** | **`16.0x` / `42.7x`** | **`0.8764`** | **`0.908 ms`** (`p95=1.569 ms`) | `4.431 ms` | `1.575 ms` |
| `antigravity_32x.pfidx` | `48 B` | **`1.29 MB`** | **`32.0x` / `85.3x`** | `0.7658` | **`0.776 ms`** (`p95=1.249 ms`) | `2.624 ms` | `2.135 ms` |

### Sealed `36/36`-Win Byte-Matched Vector Compression Benchmark

Sealed in `benchmarks/vector_quant_results.json` (Ed25519 + RFC 6962 Merkle root `4b3ae7377ccd72f462d87478daaa1de250dc2a4191e93e96f49013043e7d1408`): **9/9** wins on Recall@10 and **9/9** wins on IP_MSE against every baseline (`sq_uniform`, `pca_sq8`, `pq_kmeans`, `jl_proj`) for **`36 / 36` wins** (max `p = 8.21e-20` on R@10, max `p = 3.46e-164` on IP_MSE).

- **Honest disclosures:** `antigravity_vec.db` stores 384 active dimensions zero-padded to 1024; `antigravity_dense_384d` isolates the unpadded slice and reproduces all wins. Shared PCA/model bytes are reported explicitly per cell, and `pinforge_zero_train` (`0 B` shared state) still beats `pq_kmeans` on `9/9` cells.

---

## Live Web Studio (`pinforge serve`)

Pure-stdlib HTTP server (`pinforge/server.py`) and zero-CDN Black Amethyst UI (`pinforge/static/index.html`) with **6 interactive workspaces**:

1. **Google Stim QEC Arena:** Live `d = 3, 5, 7, 9` runner with **`C++17 Turbo`** toggle + both the `d=3..9` Turbo speedup table and the `1.2M`-shot exact table.
2. **IBM Gross Code `[[144,12,12]]`:** **v1.4 10k-Shot Log-Log Curve & `67,608`-Col Coupled `X+Z` (`p=0.004`) Card** (`PFv13-HQ` `241/10,000` vs `OSD-7 431` / `RB5 424`, WLS slopes + Clopper-Pearson 95% CIs, `67k X+Z` `4/1,000` vs `RB1 83/1,000`) + live native C++17 decoder + v1.3 SOTA Dominance card + v1.2 circuit-level leaderboard + `180,000`-shot phenomenological table.
3. **Real `Qwen2.5-1.5B` KV-Cache:** **v1.3 GPU/Metal Speedup & Live 4K `PinForgeKVCache` Card** (`12.55 ms` Metal, `15.85 MB` vs `113.72 MB` FP16, `5/5` 4-bit 4K NIAH) + **2026 SOTA `WikiText-2` + 4-Task `RULER` leaderboard** (incl. `KVQuant-1%-Sparse` across `4x/8x`, plus `16x` PolarQuant reversal) + v1.1 28-layer Passkey NIAH card.
4. **Vector Comp + Live `16x` Index:** Live `/api/search-index` semantic search over `28,187` vectors in `2.58 MB` + live `8x/16x/32x` compression arena + sealed `36/36`-win table.
5. **Live R&D Compiler:** Run all four stages live with inline SVG Pareto frontier and disjoint-silo arXiv inspirations.
6. **Cryptographic Ledger:** Overview grid + live Ed25519 + RFC 6962 Merkle verifier and 1-byte tamper test for **all 10 sealed receipts** and live forge runs.
7. **1-Click Preprint PDFs:** Header pills serve `GET /papers/pinforge_qec_sota.pdf` and `GET /papers/pinforge_kvcache_sota.pdf` directly via a strict allowlist.

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `pinforge missions [--json]` | Show missions plus live `stim`, `pymatching`, `numba`, `cpp17_turbo`, `qwen_sealed`, `live_index`, and arXiv status |
| `pinforge forge --mission <stim_qec\|vector_quant\|rosenbrock> ...` | Run 4-stage compiler and emit a sealed report |
| `pinforge verify-qec [--distance 3\|5\|7\|9 --backend auto\|cpp\|numba --turbo --p 0.005 --shots 10000]` | Live Google `stim` + `pymatching` head-to-head |
| `pinforge verify-gross [--code bb_72\|bb_90\|bb_108\|gross_144\|two_gross_288 --noise-model code_capacity\|phenomenological\|circuit --schedule seamforge-v03-opt\|ibm-bravyi\|legacy-v15\|block --p 0.03 --shots 3000]` | Live native C++17 IBM Bivariate Bicycle qLDPC decoding (code-capacity, phenomenological, or depth-7 circuit-level) |
| `pinforge verify-quant [--ratio 8\|16\|32 --n-vectors 4000 --dim 256]` | Live byte-matched vector compression head-to-head |
| `pinforge search "<query>" [--top-k 8 --index 16x\|32x --json]` | Live search over local `~/.local/share/pinforge/antigravity_*.pfidx` |
| `pinforge verify-ledger <path>` | Verify Ed25519 + RFC 6962 Merkle integrity (exit `0` valid, `1` invalid/tampered) |
| `pinforge serve [--host 127.0.0.1 --port 8767]` | Launch the 6-workspace live Web Studio |

---

## Testing & CI

```bash
ruff check .
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs on `ubuntu-latest` (Python 3.12 + `g++`), compiles `pinforge/native/cavity_core.cpp`, verifies lazy top-level imports (`torch` and `sinter` not loaded on `import pinforge`), runs `ruff check .`, `pytest -v` (covering C++17 exact parity, `relay_bp_ensemble_osd_batch` + `v13` exact syndrome satisfaction, live `PinForgeSinterDecoder` inside `sinter.collect`, depth-7 circuit-level IBM `[[72,12,6]]` & `[[144,12,12]]` noiseless DEM checks, Colab `.ipynb` AST checks, Triton reference parity & `PinForgeKVCache` packing when `torch`/`transformers` present, all 10 sealed Ed25519 receipts, `/papers/<name>` allowlist serving, live HTTP API endpoints, and CLI subcommands), and executes CLI smoke checks for `verify-quant`, `verify-qec --backend cpp --turbo`, and `verify-gross --code gross_144`.

---

## License

MIT

---

Maintained by [Dico Angelo](https://github.com/Dicoangelo) / [Metaventions AI](https://www.metaventionsai.com/) | [The Convergence Horizon](https://horizon.metaventionsai.com/) ([Issue #011](https://horizon.metaventionsai.com/horizon/2026-12-22-cross-silo-compiler-qldpc-cavity-osd-dc-kv-cache) | [Issue #013](https://horizon.metaventionsai.com/horizon/2026-12-25-seamforge-v03-closing-formal-physical-seam)) | [SeamForge](https://github.com/Dicoangelo/seamforge) | [Harness Index](https://index.metaventionsai.com/) | [Command HQ](https://hq.metaventionsai.com/)
