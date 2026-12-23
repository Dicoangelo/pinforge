# arXiv Submission Packet (PinForge v1.5)

Both source tarballs are standalone-verified, pure 7-bit ASCII, include portable `\pdfoutput=1` directives, contain zero compiled paper PDFs, and exclude `.DS_Store` / macOS resource forks.

---

## Paper 1: QEC (`quant-ph`) - Ready to Upload Immediately (Includes `[[108,8,10]]` & `[[288,12,18]]` Two-Gross)

- **Upload URL:** https://arxiv.org/submit
- **Source Tarball:** `/Users/dicoangelo/projects/apps/pinforge/papers/arxiv_qec_v15_source.tar.gz` (`pinforge_qec_sota.tex` + 4 vector figures)
- **Reference PDF (do NOT upload with tarball; for preview only):** `/Users/dicoangelo/projects/apps/pinforge/papers/pinforge_qec_sota.pdf`
- **Primary Category:** `quant-ph` (Quantum Physics)
- **Secondary Cross-Lists:** `cs.IT` (Information Theory), `cs.PF` (Performance)
- **Authors:** `Dico Angelo`
- **Affiliation (optional):** `Independent Researcher, Metaventions AI`
- **ORCID iD:** `https://orcid.org/0009-0001-6291-7311`
- **Google Scholar:** `https://scholar.google.com/citations?user=zT3WqY8AAAAJ`
- **License:** `arXiv.org perpetual, non-exclusive license` (or `CC BY 4.0`)
- **Comments:** `15 pages, 4 figures. Zero-retuning IBM [[108,8,10]], [[144,12,12]] Gross, and [[288,12,18]] Two-Gross sweeps, C++17 decoder, Google sinter 1.16.0 plugin, and six Ed25519 + RFC 6962 Merkle QEC benchmark receipts at https://github.com/Dicoangelo/pinforge`

### Title
```text
PinForge-CavityOSD v1.3: Unscaled Disordered-Memory Relay-BP, Sparse Memory Queues, and Ensemble Cavity OSD-CS for Circuit-Level IBM Bivariate Bicycle qLDPC and Surface Codes
```

### Plain-Text Abstract (1815 / 1,920 chars)
```text
Decoding quantum low-density parity-check (qLDPC) codes under circuit-level depolarizing noise requires handling hook errors, short Tanner-graph cycles, and trapping sets where belief propagation (BP) fails to converge. We present PinForge-CavityOSD v1.3, a zero-dependency C++17 decoder (with a Google sinter plugin) combining unscaled min-sum updates inside per-iteration disordered-memory Relay-BP, an exact sparse dirty-variable memory queue, and an ensemble-averaged cavity LLR fallback via bitpacked GF(2) ordered statistics decoding with combination sweep (weight 1 to 4). Against unmodified ldpc 2.4.1 (BP+OSD-7, BP+LSD-0) and IBM relay-bp 0.3.0 (RB1, RB5) on identical Stim 1.16.0 syndromes for the IBM [[144,12,12]] Gross code (R=12 Z-sector, 936x8,784) at p=0.004, PFv13-HQ reaches p_L=0.0260 on 5,000 shots (-43.0% vs OSD-7, -42.5% vs RB5) and 0.0241 on a fresh 10,000-shot/cell sweep (35,000 unseen shots; -44.1% vs OSD-7, p=6.35e-25, 3.14x faster 1T; -43.2% vs RB5, p=8.41e-26, 1.53x faster) with 100.0% exact syndrome satisfaction. On the full coupled X+Z Gross code (1,728x67,608) at p=0.004, PFv13-HQ logs 4/1,000 vs 83/1,000 for RB1 (p=6.78e-23) at equal 1T latency. Crucially, a zero-retuning generalization sweep (9,500 further shots) on [[108,8,10]] (216 qubits) and [[288,12,18]] Two-Gross (576 qubits, R=18, 2,736x26,208) shows the advantage widens sharply with code size: on Two-Gross at p=0.004 (1,500 shots), PFv13-HQ hits 7/1,500 (100% exact) vs 158/1,500 for RB5 (-95.6%, 151 fixed / 0 broken, p=7.01e-46, 3.45x faster 1T / 17.0x 8T) and 81/1,500 for LSD-0 (-91.4%, p=2.04e-21, 1.55x faster 1T), while PFv13-Fast (20/1,500) runs 7.04x faster 1T than RB5 and 31.4x faster than OSD-7 probes (4.03 s/shot). All six QEC receipts carry Ed25519 + RFC 6962 Merkle seals; all ties and speed gaps are disclosed.
```

---

## Paper 2: KV-Cache (`cs.LG`) - Ready to Upload Immediately (Includes Live A100 Native BF16 4K-16K + T4 + MLX)

- **Upload URL:** https://arxiv.org/submit
- **Source Tarball:** `/Users/dicoangelo/projects/apps/pinforge/papers/arxiv_kvcache_v15_source.tar.gz` (`pinforge_kvcache_sota.tex` + 4 vector figures)
- **Reference PDF (preview only):** `/Users/dicoangelo/projects/apps/pinforge/papers/pinforge_kvcache_sota.pdf` (11 pages)
- **Primary Category:** `cs.LG` (Machine Learning)
- **Secondary Cross-Lists:** `cs.CL` (Computation and Language), `cs.AR` (Hardware Architecture)
- **Authors:** `Dico Angelo`
- **Affiliation (optional):** `Independent Researcher, Metaventions AI`
- **ORCID iD:** `https://orcid.org/0009-0001-6291-7311`
- **Google Scholar:** `https://scholar.google.com/citations?user=zT3WqY8AAAAJ`
- **License:** `arXiv.org perpetual, non-exclusive license` (or `CC BY 4.0`)
- **Comments:** `11 pages, 4 figures. Includes live NVIDIA A100-SXM4-40GB full native BF16 (4K-16K) and Tesla T4 Qwen2.5-7B-Instruct + Triton CUDA + Apple MLX Metal benchmarks, PinForgeKVCache (transformers 4.x/5.x), and six Ed25519 + RFC 6962 Merkle receipts at https://github.com/Dicoangelo/pinforge`

### Title
```text
PinForge-QuasiQuant v1.3: GPU-Native DC-Centered Hadamard Lloyd-Max KV-Cache, Live 4K transformers.Cache, and 36/36-Win Vector Compression
```

### Plain-Text Abstract (1810 / 1,920 chars)
```text
Key-value (KV) caches bound memory capacity and bandwidth during long-context LLM decoding. Auditing live prefill caches reveals an extreme static channel bias in Layer 0 keys of Qwen/Qwen2.5-1.5B (99.95% DC energy vs 53.04% median) and Qwen/Qwen2.5-7B-Instruct (99.78% DC energy in both NF4 and full native BF16 weights vs 47.63% median) that degrades rotation-only quantizers unless removed. We present PinForge-QuasiQuant v1.3, a strictly byte-packed, zero-training KV-cache codec combining prompt-local FP16 per-channel key mean subtraction (mu_K, 2 B/head/ch), two-round staggered FWHT, Panter-Dite Gaussian Lloyd-Max quantization, and a per-token FP16 MMSE scale, accelerated by PyTorch MPS/CUDA, K-tiled zero-reshape Triton CUDA, and Apple MLX Metal shaders, plus drop-in PinForgeKVCache (transformers 4.x/5.x). On live NVIDIA A100-SXM4-40GB with full unquantized native BF16 Qwen2.5-7B-Instruct weights (weights_4bit_nf4=False), fused Triton CUDA achieves packed_bytes_exact_match=True across FP16 and BF16 and runs 16,384 tok x 28L in 22.90 ms at 4-bit (4.48x vs PyTorch CUDA) and 24.10 ms at 2-bit (1.96x; 7.69 ms decode). Live native-BF16 PinForgeKVCache scales from 4K to 16,384 tokens, shrinking KV bytes from 899.45 MB to 233.17 MB (4-bit, 3.86x) and 120.96 MB (2-bit, 7.44x, 776 MB peak VRAM saved, 86.1% BF16 speed) while scoring 5/5 (100%) live Passkey NIAH at both 4K (~3,773 tok) and 8K (~7,553 tok) across BF16, 4-bit, and 2-bit. On native-BF16 8,192-tok WikiText-2 (PPL 3.5799), PFv13 beats KVQuant-1%-Sparse at both bit widths with 8.5%-15.3% less RAM: 4-bit KL drops -46.6% (0.00380 vs 0.00712, p=1.21e-5) and 2-bit wins both PPL (3.7226 vs 3.7738) and KL (0.11951 vs 0.12983, p=0.476, n.s.; -52.9% vs PolarQuant*, p=5.38e-17). We retain T4 NF4, 1.5B MLX (101.4x, 75.0% RULER), 36/36 vector wins, and all caveats across six Ed25519 + Merkle receipts.
```
