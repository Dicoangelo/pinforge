# arXiv Submission Packet (PinForge v1.3)

Both source tarballs are standalone-verified, pure 7-bit ASCII, include portable `\pdfoutput=1` directives, contain zero compiled paper PDFs, and exclude `.DS_Store` / macOS resource forks.

---

## Paper 1: QEC (`quant-ph`) - Ready to Upload Immediately

- **Upload URL:** https://arxiv.org/submit
- **Source Tarball:** `/Users/dicoangelo/projects/apps/pinforge/papers/arxiv_qec_v13_source.tar.gz` (106 KB; `pinforge_qec_sota.tex` + 3 vector figures)
- **Reference PDF (do NOT upload with tarball; for preview only):** `/Users/dicoangelo/projects/apps/pinforge/papers/pinforge_qec_sota.pdf` (13 pages)
- **Primary Category:** `quant-ph` (Quantum Physics)
- **Secondary Cross-Lists:** `cs.IT` (Information Theory), `cs.PF` (Performance)
- **Authors:** `Dico Angelo`
- **Affiliation (optional):** `Independent Researcher, Metaventions AI`
- **ORCID iD:** `https://orcid.org/0009-0001-6291-7311`
- **Google Scholar:** `https://scholar.google.com/citations?user=zT3WqY8AAAAJ`
- **License:** `arXiv.org perpetual, non-exclusive license` (or `CC BY 4.0`)
- **Comments:** `13 pages, 3 figures. Code, C++17 decoder, Google sinter 1.16.0 plugin, and five Ed25519 + RFC 6962 Merkle QEC benchmark receipts at https://github.com/Dicoangelo/pinforge`

### Title
```text
PinForge-CavityOSD v1.3: Unscaled Disordered-Memory Relay-BP, Sparse Memory Queues, and Ensemble Cavity OSD-CS for Circuit-Level IBM Bivariate Bicycle qLDPC and Surface Codes
```

### Plain-Text Abstract (1793 / 1,920 chars)
```text
Decoding quantum low-density parity-check (qLDPC) codes under circuit-level depolarizing noise requires handling hook errors, short Tanner-graph cycles, and trapping sets where belief propagation (BP) fails to converge. We present PinForge-CavityOSD v1.3, a zero-dependency C++17 decoder (with a Google sinter plugin) combining unscaled min-sum updates inside per-iteration disordered-memory Relay-BP, an exact sparse dirty-variable memory queue, and an ensemble-averaged cavity LLR fallback via bitpacked GF(2) ordered statistics decoding with combination sweep (weight 1 to 4). Against unmodified ldpc 2.4.1 (BP+OSD-7, BP+LSD-0) and IBM relay-bp 0.3.0 (RB1, RB5) on identical Stim 1.16.0 syndromes for the IBM [[144,12,12]] Gross code (R=12 Z-sector, 936x8,784) at p=0.004, PFv13-HQ reaches a logical block error rate of 0.0260 on 5,000 shots (-43.0% vs BP+OSD-7, p=3.86e-14, 4.47x faster 1-thread; -42.5% vs RB5, p=1.28e-15, 2.40x faster) with 100.0% exact syndrome satisfaction. A fresh-seed sweep (35,000 further shots, Clopper-Pearson 95% intervals) confirms this at 10,000 shots/cell: at p=0.004, PFv13-HQ reaches 0.0241 (-44.1% vs BP+OSD-7, p=6.35e-25, 3.14x faster; -43.2% vs RB5, p=8.41e-26, 1.53x faster). Weighted log-log fits over p in {0.002, 0.003, 0.004} give slope 7.56+/-0.60 for PFv13-HQ versus 8.18 to 8.61 for RB1, RB5, and BP+OSD-7 (within 1.31 combined standard errors), and all six decoders tie at the p=0.002 floor. On the full coupled X+Z Gross code (1,728x67,608), PFv13-Fast records 1 logical error in 2,500 shots across p<=0.003 (two independent runs), and at p=0.004 PFv13-HQ records 4/1,000 versus 83/1,000 for RB1 (p=6.78e-23) at equal 1-thread latency. All receipts carry Ed25519 + RFC 6962 Merkle signatures; non-significant ties and speed gaps are disclosed.
```

---

## Paper 2: KV-Cache (`cs.LG`) - Ready to Upload Immediately (Includes Live 7B Tesla T4 + Triton CUDA)

- **Upload URL:** https://arxiv.org/submit
- **Source Tarball:** `/Users/dicoangelo/projects/apps/pinforge/papers/arxiv_kvcache_v13_source.tar.gz`
- **Reference PDF (preview only):** `/Users/dicoangelo/projects/apps/pinforge/papers/pinforge_kvcache_sota.pdf`
- **Primary Category:** `cs.LG` (Machine Learning)
- **Secondary Cross-Lists:** `cs.CL` (Computation and Language), `cs.AR` (Hardware Architecture)
- **Authors:** `Dico Angelo`
- **Affiliation (optional):** `Independent Researcher, Metaventions AI`
- **ORCID iD:** `https://orcid.org/0009-0001-6291-7311`
- **Google Scholar:** `https://scholar.google.com/citations?user=zT3WqY8AAAAJ`
- **License:** `arXiv.org perpetual, non-exclusive license` (or `CC BY 4.0`)
- **Comments:** `11 pages, 3 figures. Includes live NVIDIA Tesla T4 Qwen2.5-7B-Instruct + Triton CUDA + Apple MLX Metal benchmarks, PinForgeKVCache (transformers 4.x/5.x), and Ed25519 + RFC 6962 Merkle receipts at https://github.com/Dicoangelo/pinforge`

### Title
```text
PinForge-QuasiQuant v1.3: GPU-Native DC-Centered Hadamard Lloyd-Max KV-Cache, Live 4K transformers.Cache, and 36/36-Win Vector Compression
```

### Plain-Text Abstract (1778 / 1,920 chars)
```text
Key-value (KV) caches bound memory capacity and bandwidth during long-context LLM decoding. Auditing live prefill caches reveals an extreme static channel bias in Layer 0 keys of both Qwen/Qwen2.5-1.5B (99.95% DC energy vs 53.04% median) and Qwen/Qwen2.5-7B-Instruct (99.78% DC energy vs 47.66% median) that degrades rotation-only quantizers unless removed. We present PinForge-QuasiQuant v1.3, a strictly byte-packed, zero-training KV-cache codec combining prompt-local FP16 per-channel key mean subtraction (mu_K, 2 B/head/ch), two-round staggered FWHT, Panter-Dite Gaussian Lloyd-Max quantization, and a per-token FP16 MMSE scale, accelerated by PyTorch MPS/CUDA, K-tiled zero-reshape Triton CUDA, and Apple MLX Metal shaders, plus a drop-in PinForgeKVCache (transformers 4.x/5.x). On live NVIDIA Tesla T4 (Qwen2.5-7B-Instruct, NF4 weights, BF16/FP16 KV caches), fused Triton CUDA achieves exact bit parity (max_abs_diff=0.0) and runs 8,192 tok x 28L in 41.09 ms at 4-bit (6.70x vs PyTorch CUDA) and 42.92 ms at 2-bit (2.67x; 8.35 ms decode). In live 7B 4K model.generate(), PinForgeKVCache shrinks KV bytes from 227.45 MB to 59.92 MB (4-bit, 3.80x) and 31.71 MB (2-bit, 7.17x, 1.59 vs 1.64 tok/s), preserving 5/5 (100%) live 2,933-tok Passkey NIAH at both 4-bit and 2-bit. On 7B 4K WikiText-2 (FP16 PPL 4.4409), PFv13 beats KVQuant-1%-Sparse on 2-bit PPL (4.9347 vs 5.2676, 15.4% less RAM) and 4-bit KL (0.00781 vs 0.00886, p=0.0323, 8.5% less RAM). On 1.5B (Apple Silicon), MLX Metal hits 101.4x (4-bit) and 96.7x (2-bit) over NumPy CPU, and PFv13 leads 2-bit 4-task RULER (75.0% vs KVQuant-1%-Sparse 68.8%, KIVI 35.4%). The same codec wins 36/36 vector quantization cells and powers a 0.908 ms 16x index over 28,187 vectors; all five receipts carry Ed25519 + Merkle seals.
```
