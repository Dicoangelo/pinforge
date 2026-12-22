#!/usr/bin/env python3
"""PinForge v1.3 GPU-Native KV-Cache Benchmark & Ed25519/Merkle Seal Runner.

Benchmarks four sections on live Qwen/Qwen2.5-1.5B (local_files_only=True, MPS float16):
1. Kernel Parity & Speedup (1,024 tok x 28 layers):
   - v1.2 NumPy CPU reference vs PyTorch MPS (FWHT butterfly & Ortho-GEMM)
   - Apple MLX @mx.compile + fused custom Metal threadgroup-SRAM FWHT shader
   - Triton CUDA kernel graceful import guard + exact parity check
2. Live HuggingFace model.generate(..., past_key_values=PinForgeKVCache(bits=2|4)):
   - Context lengths 512, 1,024, 2,048, and 4,096 tokens (+ 64 generated tokens)
   - Real allocated live tensor bytes (MB) & effective bpd inside PinForgeKVCache
   - Real end-to-end prefill latency & decode tok/s vs FP16 DynamicCache
   - Live 2,048-token & 4,096-token Passkey Needle-in-a-Haystack generation accuracy
3. Exact KVQuant-1%-Sparse (NeurIPS 2024 Full Protocol) Head-to-Head:
   - Exact same official Salesforce/wikitext wikitext-2-raw-v1 test (2,048 cont tok, 16 windows)
   - Exact same 4-Task RULER suite (48 live prompts, 12/task)
   - Compares fp16_oracle, kivi_2024, kvquant_nuq_2024, kvquant_1pct_sparse,
     pinforge_quasiquant_v12, and pinforge_quasiquant_v13_gpu at 4-bit and 2-bit
   - Paired two-sided Wilcoxon signed-rank & exact binomial McNemar p-values
4. Seals benchmarks/kv_v13_gpu_results.json with RFC 8032 Ed25519 + RFC 6962 Merkle root.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pinforge.crypto import seal_ledger, verify_ledger  # noqa: E402
from pinforge.kernels import (  # noqa: E402
    TRITON_AVAILABLE,
    quasiquant_decode,
    quasiquant_encode,
    quasiquant_roundtrip_kv,
    verify_triton_parity,
)
from pinforge.kv_cache import PinForgeKVCache  # noqa: E402
from pinforge.missions.kv_sota_suite import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_WIKITEXT2_PARQUET,
    _check_ruler_hit,
    _exact_mcnemar,
    _extract_haystack_paragraphs,
    _get_fwht_plan,
    _insert_at_depth,
    _mean_vec_cosine,
    _pack_fwht_lloyd_max_fast,
    _prefill_token_ids,
    _safe_wilcoxon,
    _sync_device,
    build_ruler_suite_prompts,
    build_wikitext2_windows,
    compress_kv_layer_sota,
    load_local_model,
    load_wikitext2_test_text,
)
from pinforge.missions.vector_quant import FWHTPlan, lloyd_max_gaussian  # noqa: E402

_NEEDLE_DEPTHS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
_PASSKEY_RE = re.compile(r"\b\d{7}\b")

_HEAD_TO_HEAD_METHODS: tuple[str, ...] = (
    "kivi_2024",
    "kvquant_nuq_2024",
    "kvquant_1pct_sparse",
    "pinforge_quasiquant_v12",
    "pinforge_quasiquant_v13_gpu",
)


# ---------------------------------------------------------------------------
# Pure Apple MLX Metal shader microbenchmark (optional when mlx is installed)
# ---------------------------------------------------------------------------

_METAL_ENC_SRC = r"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint bh = row / T_LEN;
threadgroup float sh[128];
threadgroup float sh2[128];
threadgroup uint codes_sh[128];

float v = float(x[row * 128 + tid]);
if (HAS_MU) {
    v -= float(mu[bh * 128 + tid]);
}
sh[tid] = v * sign0[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint h = 1; h < 128; h <<= 1) {
    uint pair = tid ^ h;
    float a = sh[tid];
    float b = sh[pair];
    float nv = ((tid & h) == 0) ? (a + b) : (b - a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float inv_sd = 0.08838834764831845f;
const float sd = 11.313708498984761f;
sh2[tid] = sh[tid] * inv_sd;
threadgroup_barrier(mem_flags::mem_threadgroup);

int src_idx = perm1[tid];
sh[tid] = sh2[src_idx] * sign1[src_idx];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint h = 1; h < 128; h <<= 1) {
    uint pair = tid ^ h;
    float a = sh[tid];
    float b = sh[pair];
    float nv = ((tid & h) == 0) ? (a + b) : (b - a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float y = sh[tid] * inv_sd;
sh2[tid] = y * y;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = 64; s > 0; s >>= 1) {
    if (tid < s) {
        sh2[tid] += sh2[tid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float norm = metal::max(metal::sqrt(sh2[0]), 1e-8f);
float yn = (y / norm) * sd;

uint code = 0;
constexpr uint N_TH = (1u << BITS) - 1u;
for (uint k = 0; k < N_TH; ++k) {
    code += (yn > thresholds[k]) ? 1u : 0u;
}
codes_sh[tid] = code;
float yh = centroids[code] * inv_sd;

sh[tid] = y * yh;
sh2[tid] = yh * yh;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = 64; s > 0; s >>= 1) {
    if (tid < s) {
        sh[tid] += sh[tid + s];
        sh2[tid] += sh2[tid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0) {
    float sc = sh[0] / metal::max(sh2[0], 1e-10f);
    scale[row] = half(metal::clamp(sc, 0.0f, 64.0f));
}
constexpr uint CPB = 8u / BITS;
constexpr uint PACKED_D = 128u / CPB;
if (tid < PACKED_D) {
    uint out_b = 0;
    for (uint j = 0; j < CPB; ++j) {
        out_b |= (codes_sh[tid * CPB + j] << (j * BITS));
    }
    packed[row * PACKED_D + tid] = uchar(out_b);
}
"""

_METAL_DEC_SRC = r"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint bh = row / T_LEN;
threadgroup float sh[128];
threadgroup float sh2[128];

constexpr uint CPB = 8u / BITS;
constexpr uint PACKED_D = 128u / CPB;
constexpr uint MASK_V = (1u << BITS) - 1u;
const float inv_sd = 0.08838834764831845f;

uint byte_col = tid / CPB;
uint shift_amt = (tid % CPB) * BITS;
uint raw_b = uint(packed[row * PACKED_D + byte_col]);
uint code = (raw_b >> shift_amt) & MASK_V;
float sc = float(scale[row]);
sh[tid] = (centroids[code] * inv_sd) * sc;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint h = 1; h < 128; h <<= 1) {
    uint pair = tid ^ h;
    float a = sh[tid];
    float b = sh[pair];
    float nv = ((tid & h) == 0) ? (a + b) : (b - a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
sh2[tid] = sh[tid] * inv_sd;
threadgroup_barrier(mem_flags::mem_threadgroup);

int inv_idx = inv_perm1[tid];
sh[tid] = sh2[inv_idx] * sign1[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint h = 1; h < 128; h <<= 1) {
    uint pair = tid ^ h;
    float a = sh[tid];
    float b = sh[pair];
    float nv = ((tid & h) == 0) ? (a + b) : (b - a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float xr = (sh[tid] * inv_sd) * sign0[tid];
if (HAS_MU) {
    xr += float(mu[bh * 128 + tid]);
}
out[row * 128 + tid] = half(xr);
"""


def _bench_mlx_metal_28l(
    k_np_layers: list[np.ndarray],
    v_np_layers: list[np.ndarray],
    *,
    bits: int,
    seed: int,
    repeats: int = 10,
) -> dict[str, Any]:
    """Benchmark pure Apple MLX @compile and fused mx.fast.metal_kernel on 28 layers."""
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    n_layers = len(k_np_layers)
    h, t_len, d = k_np_layers[0].shape
    if d != 128 or bits not in (2, 4):
        return {"available": False, "reason": f"Metal shader requires d=128 and bits in (2,4), got d={d}"}
    n_rows = h * t_len
    packed_d = d * bits // 8

    c_np, th_np, _ = lloyd_max_gaussian(bits)
    c_mx = mx.array(c_np.astype(np.float32))
    th_mx = mx.array(th_np.astype(np.float32))

    # Build per-layer MLX inputs & FWHT plans
    k_mx = [mx.array(arr.reshape(n_rows, d).astype(np.float16)) for arr in k_np_layers]
    v_mx = [mx.array(arr.reshape(n_rows, d).astype(np.float16)) for arr in v_np_layers]
    k_mu_mx = [
        mx.array(arr.astype(np.float32).mean(axis=1).astype(np.float16)) for arr in k_np_layers
    ]
    v_mu_dummy = mx.zeros((h, d), dtype=mx.float16)

    plans_k = []
    plans_v = []
    for li in range(n_layers):
        pk = FWHTPlan.build(d, 2, seed + li * 31)
        pv = FWHTPlan.build(d, 2, seed + li * 31 + 1009)
        plans_k.append(
            (
                mx.array(pk.signs[0].astype(np.float32)),
                mx.array(pk.signs[1].astype(np.float32)),
                mx.array(pk.perms[1].astype(np.int32)),
                mx.array(pk.inv_perms[1].astype(np.int32)),
            )
        )
        plans_v.append(
            (
                mx.array(pv.signs[0].astype(np.float32)),
                mx.array(pv.signs[1].astype(np.float32)),
                mx.array(pv.perms[1].astype(np.int32)),
                mx.array(pv.inv_perms[1].astype(np.int32)),
            )
        )
    mx.eval(*k_mx, *v_mx, *k_mu_mx, v_mu_dummy, c_mx, th_mx)

    # Compile custom fused Metal kernels
    enc_k_fn = mx.fast.metal_kernel(
        name=f"pf_qq_enc_k_{bits}b",
        input_names=["x", "mu", "sign0", "sign1", "perm1", "centroids", "thresholds"],
        output_names=["packed", "scale"],
        source=_METAL_ENC_SRC,
    )
    enc_v_fn = mx.fast.metal_kernel(
        name=f"pf_qq_enc_v_{bits}b",
        input_names=["x", "mu", "sign0", "sign1", "perm1", "centroids", "thresholds"],
        output_names=["packed", "scale"],
        source=_METAL_ENC_SRC,
    )
    dec_k_fn = mx.fast.metal_kernel(
        name=f"pf_qq_dec_k_{bits}b",
        input_names=["packed", "scale", "mu", "sign0", "sign1", "inv_perm1", "centroids"],
        output_names=["out"],
        source=_METAL_DEC_SRC,
    )
    dec_v_fn = mx.fast.metal_kernel(
        name=f"pf_qq_dec_v_{bits}b",
        input_names=["packed", "scale", "mu", "sign0", "sign1", "inv_perm1", "centroids"],
        output_names=["out"],
        source=_METAL_DEC_SRC,
    )

    def _run_enc_layer(li: int):
        s0k, s1k, p1k, _ = plans_k[li]
        s0v, s1v, p1v, _ = plans_v[li]
        pk_out, sk_out = enc_k_fn(
            inputs=[k_mx[li], k_mu_mx[li], s0k, s1k, p1k, c_mx, th_mx],
            template=[("HAS_MU", True), ("BITS", bits), ("T_LEN", t_len)],
            grid=(n_rows * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, packed_d), (n_rows,)],
            output_dtypes=[mx.uint8, mx.float16],
        )
        pv_out, sv_out = enc_v_fn(
            inputs=[v_mx[li], v_mu_dummy, s0v, s1v, p1v, c_mx, th_mx],
            template=[("HAS_MU", False), ("BITS", bits), ("T_LEN", t_len)],
            grid=(n_rows * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, packed_d), (n_rows,)],
            output_dtypes=[mx.uint8, mx.float16],
        )
        return pk_out, sk_out, pv_out, sv_out

    def _run_dec_layer(li: int, pk_out: Any, sk_out: Any, pv_out: Any, sv_out: Any):
        s0k, s1k, _, ip1k = plans_k[li]
        s0v, s1v, _, ip1v = plans_v[li]
        dk_out = dec_k_fn(
            inputs=[pk_out, sk_out, k_mu_mx[li], s0k, s1k, ip1k, c_mx],
            template=[("HAS_MU", True), ("BITS", bits), ("T_LEN", t_len)],
            grid=(n_rows * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, d)],
            output_dtypes=[mx.float16],
        )[0]
        dv_out = dec_v_fn(
            inputs=[pv_out, sv_out, v_mu_dummy, s0v, s1v, ip1v, c_mx],
            template=[("HAS_MU", False), ("BITS", bits), ("T_LEN", t_len)],
            grid=(n_rows * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, d)],
            output_dtypes=[mx.float16],
        )[0]
        return dk_out, dv_out

    # Verify exact parity against NumPy v1.2 on layer 0
    pk0, sk0, pv0, sv0 = _run_enc_layer(0)
    dk0, dv0 = _run_dec_layer(0, pk0, sk0, pv0, sv0)
    mx.eval(dk0, dv0)
    ref_k, _, _, _ = _pack_fwht_lloyd_max_fast(
        k_np_layers[0].astype(np.float32), bits=bits, plan=_get_fwht_plan(d, 2, seed), center_channels=True
    )
    ref_v, _, _, _ = _pack_fwht_lloyd_max_fast(
        v_np_layers[0].astype(np.float32),
        bits=bits,
        plan=_get_fwht_plan(d, 2, seed + 1009),
        center_channels=False,
    )
    max_dk = float(np.max(np.abs(np.asarray(dk0).reshape(h, t_len, d) - ref_k.astype(np.float16))))
    max_dv = float(np.max(np.abs(np.asarray(dv0).reshape(h, t_len, d) - ref_v.astype(np.float16))))

    # Warmup
    enc_cache = [_run_enc_layer(li) for li in range(n_layers)]
    dec_cache = [_run_dec_layer(li, *enc_cache[li]) for li in range(n_layers)]
    mx.eval(*[x for tup in enc_cache for x in tup], *[x for tup in dec_cache for x in tup])

    # Time encode, decode, and combined roundtrip (plus K mean computation inside encode!)
    q_runs: list[float] = []
    d_runs: list[float] = []
    tot_runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        # Include live prompt-local K channel mean computation on Metal GPU!
        mus_live = [
            mx.mean(k_mx[li].reshape(h, t_len, d).astype(mx.float32), axis=1).astype(mx.float16)
            for li in range(n_layers)
        ]
        enc_live = []
        for li in range(n_layers):
            s0k, s1k, p1k, _ = plans_k[li]
            s0v, s1v, p1v, _ = plans_v[li]
            pk_o, sk_o = enc_k_fn(
                inputs=[k_mx[li], mus_live[li], s0k, s1k, p1k, c_mx, th_mx],
                template=[("HAS_MU", True), ("BITS", bits), ("T_LEN", t_len)],
                grid=(n_rows * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_rows, packed_d), (n_rows,)],
                output_dtypes=[mx.uint8, mx.float16],
            )
            pv_o, sv_o = enc_v_fn(
                inputs=[v_mx[li], v_mu_dummy, s0v, s1v, p1v, c_mx, th_mx],
                template=[("HAS_MU", False), ("BITS", bits), ("T_LEN", t_len)],
                grid=(n_rows * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_rows, packed_d), (n_rows,)],
                output_dtypes=[mx.uint8, mx.float16],
            )
            enc_live.append((pk_o, sk_o, pv_o, sv_o, mus_live[li]))
        mx.eval(*[x for tup in enc_live for x in tup])
        t1 = time.perf_counter()

        dec_live = []
        for li in range(n_layers):
            pk_o, sk_o, pv_o, sv_o, mu_o = enc_live[li]
            s0k, s1k, _, ip1k = plans_k[li]
            s0v, s1v, _, ip1v = plans_v[li]
            dk_o = dec_k_fn(
                inputs=[pk_o, sk_o, mu_o, s0k, s1k, ip1k, c_mx],
                template=[("HAS_MU", True), ("BITS", bits), ("T_LEN", t_len)],
                grid=(n_rows * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_rows, d)],
                output_dtypes=[mx.float16],
            )[0]
            dv_o = dec_v_fn(
                inputs=[pv_o, sv_o, v_mu_dummy, s0v, s1v, ip1v, c_mx],
                template=[("HAS_MU", False), ("BITS", bits), ("T_LEN", t_len)],
                grid=(n_rows * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_rows, d)],
                output_dtypes=[mx.float16],
            )[0]
            dec_live.extend((dk_o, dv_o))
        mx.eval(*dec_live)
        t2 = time.perf_counter()
        q_runs.append((t1 - t0) * 1000.0)
        d_runs.append((t2 - t1) * 1000.0)
        tot_runs.append((t2 - t0) * 1000.0)

    return {
        "available": True,
        "mlx_device": str(mx.default_device()),
        "quant_ms": round(float(np.median(q_runs)), 3),
        "dequant_ms": round(float(np.median(d_runs)), 3),
        "total_ms": round(float(np.median(tot_runs)), 3),
        "max_abs_diff_k_vs_v12": round(max_dk, 6),
        "max_abs_diff_v_vs_v12": round(max_dv, 6),
    }


# ---------------------------------------------------------------------------
# Section 1: Kernel parity + 28-layer x 1,024-token speed benchmarks
# ---------------------------------------------------------------------------


def _run_kernel_parity_and_speed(
    model: Any,
    device: str,
    wt2_ids: list[int],
    *,
    seed: int = 20261222,
    repeats: int = 5,
) -> dict[str, Any]:
    prof_ids = wt2_ids[:1024]
    prof_sample = _prefill_token_ids(model, device, prof_ids, None, sample_id="prof_1024", task="profile")
    n_layers = len(prof_sample.k_layers)
    fp16_bytes = sum(int(k.nbytes + v.nbytes) for k, v in zip(prof_sample.k_layers, prof_sample.v_layers))

    kt_l = [torch.from_numpy(np.ascontiguousarray(k))[None].to(device) for k in prof_sample.k_layers]
    vt_l = [torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for v in prof_sample.v_layers]

    parity: dict[str, Any] = {}
    speed: dict[str, Any] = {}
    triton_check = {
        "triton_cuda_available": TRITON_AVAILABLE,
        "2bit": verify_triton_parity(bits=2, seed=seed, device=device),
        "4bit": verify_triton_parity(bits=4, seed=seed, device=device),
    }

    for bits in (4, 2):
        lbl = f"{16 // bits}x_{bits}bit"
        # 1. Exact parity against v1.2 NumPy reference across layer 0 (real Qwen KV tensors!)
        ref_res = compress_kv_layer_sota(
            prof_sample.k_layers[0],
            prof_sample.v_layers[0],
            method="pinforge_quasiquant_v12",
            bits=bits,
            layer_idx=0,
            seed=seed,
            compute_eff_cos=False,
        )
        p_rows: dict[str, Any] = {}
        for tf in ("fwht", "ortho_gemm"):
            pk = quasiquant_encode(
                kt_l[0], bits=bits, rounds=2, seed=seed, center_channels=True, transform=tf
            )
            pv = quasiquant_encode(
                vt_l[0], bits=bits, rounds=2, seed=seed + 1009, center_channels=False, transform=tf
            )
            kh_t = quasiquant_decode(pk, out_dtype=torch.float16, transform=tf)[0].cpu().numpy()
            vh_t = quasiquant_decode(pv, out_dtype=torch.float16, transform=tf)[0].cpu().numpy()
            max_dk = float(np.max(np.abs(kh_t.astype(np.float32) - ref_res.k_hat_fp16.astype(np.float32))))
            max_dv = float(np.max(np.abs(vh_t.astype(np.float32) - ref_res.v_hat_fp16.astype(np.float32))))
            cos_k = _mean_vec_cosine(kh_t.astype(np.float32), ref_res.k_hat_fp16.astype(np.float32))
            cos_v = _mean_vec_cosine(vh_t.astype(np.float32), ref_res.v_hat_fp16.astype(np.float32))
            p_rows[tf] = {
                "max_abs_diff_k": round(max_dk, 6),
                "max_abs_diff_v": round(max_dv, 6),
                "cosine_k_vs_v12": round(cos_k, 8),
                "cosine_v_vs_v12": round(cos_v, 8),
                "exact_bytes_match": bool(pk.nbytes_total() + pv.nbytes_total() == ref_res.total_bytes),
                "total_bytes_layer0": int(pk.nbytes_total() + pv.nbytes_total()),
            }
        parity[lbl] = p_rows

        # 2. Live 28-layer x 1,024-token timings: v1.2 NumPy CPU vs PyTorch MPS vs MLX Metal
        v12_q, v12_d, v12_t = [], [], []
        kvq1_q, kvq1_d, kvq1_t = [], [], []
        for rep in range(3):
            qt = dt = 0.0
            for li in range(n_layers):
                r = compress_kv_layer_sota(
                    prof_sample.k_layers[li],
                    prof_sample.v_layers[li],
                    method="pinforge_quasiquant_v12",
                    bits=bits,
                    layer_idx=li,
                    seed=seed,
                    compute_eff_cos=False,
                )
                qt += r.quant_ms
                dt += r.dequant_ms
            if rep > 0:
                v12_q.append(qt)
                v12_d.append(dt)
                v12_t.append(qt + dt)

            qt2 = dt2 = 0.0
            for li in range(n_layers):
                r2 = compress_kv_layer_sota(
                    prof_sample.k_layers[li],
                    prof_sample.v_layers[li],
                    method="kvquant_1pct_sparse",
                    bits=bits,
                    layer_idx=li,
                    seed=seed,
                    compute_eff_cos=False,
                )
                qt2 += r2.quant_ms
                dt2 += r2.dequant_ms
            if rep > 0:
                kvq1_q.append(qt2)
                kvq1_d.append(dt2)
                kvq1_t.append(qt2 + dt2)

        v12_tot_ms = float(np.median(v12_t))
        s_entry: dict[str, Any] = {
            "v12_numpy_cpu": {
                "quant_ms": round(float(np.median(v12_q)), 2),
                "dequant_ms": round(float(np.median(v12_d)), 2),
                "total_ms": round(v12_tot_ms, 2),
                "speedup_vs_v12_cpu": 1.0,
            },
            "kvquant_1pct_sparse_numpy_cpu": {
                "quant_ms": round(float(np.median(kvq1_q)), 2),
                "dequant_ms": round(float(np.median(kvq1_d)), 2),
                "total_ms": round(float(np.median(kvq1_t)), 2),
                "speedup_vs_v12_cpu": round(v12_tot_ms / float(np.median(kvq1_t)), 3),
            },
        }
        for tf in ("fwht", "ortho_gemm"):
            # Warmup
            for li in range(n_layers):
                quasiquant_roundtrip_kv(kt_l[li], vt_l[li], bits=bits, layer_idx=li, seed=seed, transform=tf)
            _sync_device(device)
            q_runs, d_runs, t_runs = [], [], []
            tot_b = 0
            for _ in range(repeats):
                _sync_device(device)
                t0 = time.perf_counter()
                pks = [
                    quasiquant_encode(
                        kt_l[li], bits=bits, rounds=2, seed=seed + li * 31,
                        center_channels=True, transform=tf,
                    )
                    for li in range(n_layers)
                ]
                pvs = [
                    quasiquant_encode(
                        vt_l[li], bits=bits, rounds=2, seed=seed + li * 31 + 1009,
                        center_channels=False, transform=tf,
                    )
                    for li in range(n_layers)
                ]
                _sync_device(device)
                t1 = time.perf_counter()
                for li in range(n_layers):
                    _ = quasiquant_decode(pks[li], out_dtype=torch.float16, transform=tf)
                    _ = quasiquant_decode(pvs[li], out_dtype=torch.float16, transform=tf)
                _sync_device(device)
                t2 = time.perf_counter()
                q_runs.append((t1 - t0) * 1000.0)
                d_runs.append((t2 - t1) * 1000.0)
                t_runs.append((t2 - t0) * 1000.0)
                tot_b = sum(p.nbytes_total() for p in pks) + sum(p.nbytes_total() for p in pvs)
            tot_ms = float(np.median(t_runs))
            s_entry[f"pytorch_{device}_{tf}"] = {
                "quant_ms": round(float(np.median(q_runs)), 2),
                "dequant_ms": round(float(np.median(d_runs)), 2),
                "total_ms": round(tot_ms, 2),
                "speedup_vs_v12_cpu": round(v12_tot_ms / tot_ms, 2),
                "kv_ram_mb": round(tot_b / (1024 * 1024), 4),
                "effective_bpd": round((tot_b * 8.0) / (fp16_bytes / 2.0), 4),
            }

        mlx_res = _bench_mlx_metal_28l(
            prof_sample.k_layers, prof_sample.v_layers, bits=bits, seed=seed, repeats=10
        )
        if mlx_res.get("available"):
            mlx_res["speedup_vs_v12_cpu"] = round(v12_tot_ms / mlx_res["total_ms"], 2)
        s_entry["mlx_fused_metal_shader"] = mlx_res
        speed[lbl] = s_entry

        print(f"  [Kernel {lbl}] Parity fwht max|dk|={p_rows['fwht']['max_abs_diff_k']:.6f} "
              f"ortho_gemm={p_rows['ortho_gemm']['max_abs_diff_k']:.6f}", flush=True)
        for bk, bv in s_entry.items():
            if bv.get("available", True):
                print(f"    {bk:32s}: q={bv['quant_ms']:6.2f}ms dq={bv['dequant_ms']:6.2f}ms "
                      f"tot={bv['total_ms']:6.2f}ms ({bv['speedup_vs_v12_cpu']:6.2f}x)", flush=True)

    return {
        "context_tokens": 1024,
        "num_layers": n_layers,
        "fp16_kv_ram_mb": round(fp16_bytes / (1024 * 1024), 4),
        "parity_vs_v12_ref": parity,
        "speed_28l_1024tok": speed,
        "triton_cuda": triton_check,
    }


# ---------------------------------------------------------------------------
# Section 2: Live model.generate() with PinForgeKVCache (512..4096) + Passkey
# ---------------------------------------------------------------------------


def _dynamic_cache_bytes(cache: Any) -> int:
    total = 0
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                total += int(layer.keys.numel() * layer.keys.element_size())
            if layer.values is not None:
                total += int(layer.values.numel() * layer.values.element_size())
    elif hasattr(cache, "key_cache"):
        for k, v in zip(cache.key_cache, cache.value_cache, strict=True):
            total += int(k.numel() * k.element_size() + v.numel() * v.element_size())
    return total


def _bench_live_generate(
    tok: Any,
    model: Any,
    device: str,
    wt2_ids: list[int],
    wt2_text: str,
    *,
    ctx_lengths: tuple[int, ...] = (512, 1024, 2048, 4096),
    gen_tokens: int = 64,
    residual_window: int = 32,
    seed: int = 20261222,
) -> dict[str, Any]:
    from transformers.cache_utils import DynamicCache

    print("\n[Live Generate] Benchmarking model.generate() across 512..4096 tokens...", flush=True)
    results_by_ctx: dict[str, Any] = {}
    eos_id = tok.eos_token_id

    for ctx_len in ctx_lengths:
        prompt_ids = torch.tensor([wt2_ids[:ctx_len]], dtype=torch.long, device=device)
        ctx_entry: dict[str, Any] = {"prefill_tokens": ctx_len, "gen_tokens": gen_tokens}

        for mode in ("fp16_dynamic", "pinforge_4bit", "pinforge_2bit"):
            def _make_cache() -> Any:
                if mode == "fp16_dynamic":
                    return DynamicCache()
                bits = 4 if mode == "pinforge_4bit" else 2
                return PinForgeKVCache(
                    bits=bits,
                    rounds=2,
                    seed=seed,
                    residual_window=residual_window,
                    transform="ortho_gemm",
                )

            # Warmup (short 4-token generate)
            c_warm = _make_cache()
            with torch.no_grad():
                _ = model.generate(
                    prompt_ids[:, : min(ctx_len, 256)],
                    max_new_tokens=4,
                    min_new_tokens=4,
                    do_sample=False,
                    pad_token_id=eos_id,
                    past_key_values=c_warm,
                )
            del c_warm
            _sync_device(device)

            # Real timed prefill + 64-token greedy decode via model.generate()
            cache = _make_cache()
            _sync_device(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    prompt_ids,
                    max_new_tokens=gen_tokens,
                    min_new_tokens=gen_tokens,
                    do_sample=False,
                    pad_token_id=eos_id,
                    past_key_values=cache,
                )
            _sync_device(device)
            total_s = time.perf_counter() - t0
            gen_count = int(out.shape[1] - ctx_len)

            # Separate prefill timing to isolate decode tok/s honestly
            c_pre = _make_cache()
            _sync_device(device)
            tp0 = time.perf_counter()
            with torch.no_grad():
                _ = model(prompt_ids, past_key_values=c_pre, use_cache=True)
            _sync_device(device)
            prefill_s = time.perf_counter() - tp0
            del c_pre

            decode_s = max(total_s - prefill_s, 1e-4)
            decode_tok_s = gen_count / decode_s
            end_to_end_tok_s = gen_count / max(total_s, 1e-4)

            if isinstance(cache, PinForgeKVCache):
                bd = cache.memory_breakdown()
                kv_bytes = int(bd["total_bytes"])
                fp16_equiv = int(bd["fp16_equiv_bytes"])
                eff_bpd = float(bd["effective_bpd"])
                ratio = float(bd["compression_ratio_vs_fp16"])
                packed_mb = round(
                    (
                        bd["packed_k_bytes"]
                        + bd["scale_k_bytes"]
                        + bd["mu_k_bytes"]
                        + bd["packed_v_bytes"]
                        + bd["scale_v_bytes"]
                    )
                    / (1024 * 1024),
                    4,
                )
                tail_mb = round(bd["tail_fp16_bytes"] / (1024 * 1024), 4)
            else:
                kv_bytes = _dynamic_cache_bytes(cache)
                fp16_equiv = kv_bytes
                eff_bpd = 16.0
                ratio = 1.0
                packed_mb = 0.0
                tail_mb = round(kv_bytes / (1024 * 1024), 4)

            ctx_entry[mode] = {
                "kv_allocated_mb": round(kv_bytes / (1024 * 1024), 4),
                "fp16_equiv_mb": round(fp16_equiv / (1024 * 1024), 4),
                "packed_prefix_mb": packed_mb,
                "live_tail_fp16_mb": tail_mb,
                "effective_bpd": round(eff_bpd, 4),
                "compression_ratio_vs_fp16": round(ratio, 4),
                "prefill_s": round(prefill_s, 4),
                "total_gen_s": round(total_s, 4),
                "decode_s_est": round(decode_s, 4),
                "decode_tok_s": round(decode_tok_s, 2),
                "end_to_end_gen_tok_s": round(end_to_end_tok_s, 2),
            }
            print(
                f"  ctx={ctx_len:4d} {mode:14s}: KV={kv_bytes/(1024*1024):6.2f} MB "
                f"({eff_bpd:5.3f} bpd, {ratio:5.2f}x) pre={prefill_s:.2f}s "
                f"tot={total_s:.2f}s dec={decode_tok_s:5.1f} tok/s",
                flush=True,
            )
            del cache, out
            if device == "mps":
                torch.mps.empty_cache()
        results_by_ctx[str(ctx_len)] = ctx_entry
        gc.collect()

    # Live Passkey NIAH via actual model.generate() at 2,048 and 4,096 tokens
    print("\n[Live Passkey NIAH] Running model.generate() at 2,048 & 4,096 tokens...", flush=True)
    paras = _extract_haystack_paragraphs(wt2_text, start_char=220_000)
    rng = np.random.default_rng(seed + 77)
    passkey_results: dict[str, Any] = {}
    for target_ctx in (2048, 4096):
        prompts_spec: list[dict[str, Any]] = []
        for idx, depth in enumerate(_NEEDLE_DEPTHS):
            chosen: list[str] = []
            tok_sum = 0
            order = rng.permutation(len(paras))
            for pi in order:
                p = paras[int(pi)]
                pt = len(tok(p, add_special_tokens=False).input_ids)
                if pt < 35 or pt > 380:
                    continue
                chosen.append(p)
                tok_sum += pt
                if tok_sum >= target_ctx - 120:
                    break
            passkey = f"{int(rng.integers(1000000, 9999999))}"
            needle = (
                f"The pass key is {passkey}. Remember it. {passkey} is the pass key."
            )
            body = _insert_at_depth(chosen, [(depth, needle)])
            prompt = (
                "There is an important info hidden inside a lot of irrelevant text. "
                f"Find it and memorize it.\n\n{body}\n\n"
                "What is the pass key? The pass key is"
            )
            ids = tok(prompt, return_tensors="pt").input_ids
            prompts_spec.append(
                {
                    "id": f"pk_{target_ctx}_{idx}",
                    "depth": float(depth),
                    "target": passkey,
                    "input_ids": ids,
                    "n_tokens": int(ids.shape[1]),
                }
            )
        lens = [sp["n_tokens"] for sp in prompts_spec]
        block: dict[str, Any] = {
            "target_tokens": target_ctx,
            "min_prompt_tokens": int(min(lens)),
            "max_prompt_tokens": int(max(lens)),
            "mean_prompt_tokens": round(float(np.mean(lens)), 1),
        }
        for mode in ("fp16_dynamic", "pinforge_4bit", "pinforge_2bit"):
            hits = 0
            details = []
            for sp in prompts_spec:
                cache = (
                    DynamicCache()
                    if mode == "fp16_dynamic"
                    else PinForgeKVCache(
                        bits=(4 if mode == "pinforge_4bit" else 2),
                        rounds=2,
                        seed=seed,
                        residual_window=residual_window,
                        transform="ortho_gemm",
                    )
                )
                inp = sp["input_ids"].to(device)
                with torch.no_grad():
                    out = model.generate(
                        inp,
                        max_new_tokens=12,
                        do_sample=False,
                        pad_token_id=eos_id,
                        past_key_values=cache,
                    )
                gen_txt = tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True)
                found = _PASSKEY_RE.findall(gen_txt)
                ok = sp["target"] in found or sp["target"] in gen_txt
                hits += int(ok)
                bpd_v = (
                    cache.effective_bpd() if isinstance(cache, PinForgeKVCache) else 16.0
                )
                details.append(
                    {
                        "id": sp["id"],
                        "depth": sp["depth"],
                        "n_tokens": sp["n_tokens"],
                        "hit": bool(ok),
                        "effective_bpd": round(bpd_v, 4),
                    }
                )
                del cache, out, inp
            block[mode] = {
                "hits": hits,
                "n": len(prompts_spec),
                "accuracy": round(hits / float(len(prompts_spec)), 4),
                "details": details,
            }
            print(
                f"  Passkey @{target_ctx:4d} ({min(lens)}..{max(lens)} tok) {mode:14s}: "
                f"{hits}/{len(prompts_spec)} ({hits / len(prompts_spec) * 100:.1f}%)",
                flush=True,
            )
            if device == "mps":
                torch.mps.empty_cache()
        passkey_results[str(target_ctx)] = block

    return {
        "residual_window": residual_window,
        "transform": "ortho_gemm",
        "context_scaling": results_by_ctx,
        "passkey_niah_live_generate": passkey_results,
    }


# ---------------------------------------------------------------------------
# Section 3: Exact KVQuant-1%-Sparse vs PinForge v1.2/v1.3 & KIVI Head-to-Head
# ---------------------------------------------------------------------------


def _compress_sample_v13(
    sample: Any,
    *,
    method: str,
    bits: int,
    seed: int,
    device: str,
    compute_eff_cos: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
    kh_all: list[np.ndarray] = []
    vh_all: list[np.ndarray] = []
    total_bytes = k_bytes = v_bytes = 0
    k_cos_l: list[float] = []
    v_cos_l: list[float] = []

    if method == "pinforge_quasiquant_v13_gpu":
        for li in range(len(sample.k_layers)):
            kt = torch.from_numpy(np.ascontiguousarray(sample.k_layers[li]))[None].to(device)
            vt = torch.from_numpy(np.ascontiguousarray(sample.v_layers[li]))[None].to(device)
            pk = quasiquant_encode(
                kt, bits=bits, rounds=2, seed=seed + li * 31,
                center_channels=True, transform="ortho_gemm",
            )
            pv = quasiquant_encode(
                vt, bits=bits, rounds=2, seed=seed + li * 31 + 1009,
                center_channels=False, transform="ortho_gemm",
            )
            kh_np = quasiquant_decode(pk, out_dtype=torch.float16, transform="ortho_gemm")[0].cpu().numpy()
            vh_np = quasiquant_decode(pv, out_dtype=torch.float16, transform="ortho_gemm")[0].cpu().numpy()
            kh_all.append(kh_np)
            vh_all.append(vh_np)
            kb = pk.nbytes_total()
            vb = pv.nbytes_total()
            k_bytes += kb
            v_bytes += vb
            total_bytes += kb + vb
            if compute_eff_cos:
                k_cos_l.append(
                    _mean_vec_cosine(sample.k_layers[li].astype(np.float32), kh_np.astype(np.float32))
                )
                v_cos_l.append(
                    _mean_vec_cosine(sample.v_layers[li].astype(np.float32), vh_np.astype(np.float32))
                )
    else:
        for li in range(len(sample.k_layers)):
            res = compress_kv_layer_sota(
                sample.k_layers[li],
                sample.v_layers[li],
                method=method,
                bits=bits,
                layer_idx=li,
                seed=seed,
                compute_eff_cos=compute_eff_cos,
            )
            kh_all.append(res.k_hat_fp16)
            vh_all.append(res.v_hat_fp16)
            total_bytes += res.total_bytes
            k_bytes += res.k_bytes
            v_bytes += res.v_bytes
            k_cos_l.append(res.k_cosine_eff)
            v_cos_l.append(res.v_cosine)

    return kh_all, vh_all, {
        "total_bytes": float(total_bytes),
        "k_bytes": float(k_bytes),
        "v_bytes": float(v_bytes),
        "k_cos": float(np.mean(k_cos_l)) if k_cos_l else 0.0,
        "v_cos": float(np.mean(v_cos_l)) if v_cos_l else 0.0,
    }


def _eval_cont_and_ruler_v13(
    tok: Any,
    model: Any,
    device: str,
    wt2_text: str,
    wt2_source_meta: dict[str, Any],
    *,
    seed: int = 20261222,
    n_wt2_windows: int = 16,
    n_ruler_per_task: int = 12,
    ruler_haystack_tokens: int = 1150,
) -> dict[str, Any]:
    from pinforge.missions.kv_sota_suite import _eval_continuation_logits

    pre_windows, cont_windows, wt2_win_meta = build_wikitext2_windows(
        tok, wt2_text, n_windows=n_wt2_windows, block_stride=1024, prefill_len=512, cont_len=128
    )
    print(
        f"\n[Head-to-Head Suite A] WikiText-2 ({n_wt2_windows} windows, "
        f"pool sha256={wt2_win_meta['token_pool_sha256'][:16]}...)",
        flush=True,
    )
    wt2_samples = []
    ref_nlls, ref_logits = [], []
    fp16_total_bytes = 0
    for wi, (pre_ids, cont_ids) in enumerate(zip(pre_windows, cont_windows, strict=True)):
        s = _prefill_token_ids(model, device, pre_ids, cont_ids, sample_id=f"wt2_{wi:02d}", task="wt2")
        nll_r, lg_r = _eval_continuation_logits(model, device, s, s.k_layers, s.v_layers, None)
        fp16_total_bytes += sum(int(k.nbytes + v.nbytes) for k, v in zip(s.k_layers, s.v_layers))
        wt2_samples.append(s)
        ref_nlls.append(nll_r)
        ref_logits.append(lg_r)

    fp16_nll = np.concatenate(ref_nlls)
    fp16_ppl = float(math.exp(float(np.mean(fp16_nll))))
    ref_ps = [torch.softmax(lg, dim=-1) for lg in ref_logits]
    ref_logps = [torch.log_softmax(lg, dim=-1) for lg in ref_logits]

    wt2_by_bits: dict[str, Any] = {}
    for bits in (4, 2):
        lbl = f"{16 // bits}x_{bits}bit"
        raw: dict[str, dict[str, np.ndarray]] = {}
        summaries: dict[str, Any] = {
            "fp16_oracle": {
                "effective_bits_per_dim": 16.0,
                "compression_ratio_vs_fp16": 1.0,
                "ppl": round(fp16_ppl, 4),
                "delta_ppl_vs_fp16": 0.0,
                "mean_kl_vs_fp16": 0.0,
                "mean_k_cosine": 1.0,
                "mean_v_cosine": 1.0,
            }
        }
        for method in _HEAD_TO_HEAD_METHODS:
            tok_nlls, tok_kls, win_nlls, win_kls, kcs, vcs = [], [], [], [], [], []
            tb = kb = vb = 0
            for wi, s in enumerate(wt2_samples):
                kh, vh, st = _compress_sample_v13(
                    s, method=method, bits=bits, seed=seed, device=device, compute_eff_cos=True
                )
                nll_q, lg_q = _eval_continuation_logits(model, device, s, kh, vh, None)
                log_q = torch.log_softmax(lg_q, dim=-1)
                kl_v = torch.clamp(torch.sum(ref_ps[wi] * (ref_logps[wi] - log_q), dim=-1), min=0.0).numpy()
                tok_nlls.append(nll_q)
                tok_kls.append(kl_v)
                win_nlls.append(float(np.mean(nll_q)))
                win_kls.append(float(np.mean(kl_v)))
                kcs.append(st["k_cos"])
                vcs.append(st["v_cos"])
                tb += int(st["total_bytes"])
                kb += int(st["k_bytes"])
                vb += int(st["v_bytes"])
            all_nll = np.concatenate(tok_nlls)
            all_kl = np.concatenate(tok_kls)
            ppl_q = float(math.exp(min(float(np.mean(all_nll)), 30.0)))
            eff_bpd = (tb * 8.0) / (fp16_total_bytes / 2.0)
            raw[method] = {
                "tok_nll": all_nll,
                "tok_kl": all_kl,
                "win_nll": np.asarray(win_nlls, dtype=np.float64),
                "win_kl": np.asarray(win_kls, dtype=np.float64),
            }
            summaries[method] = {
                "effective_bits_per_dim": round(eff_bpd, 4),
                "k_effective_bpd": round((kb * 8.0) / (fp16_total_bytes / 4.0), 4),
                "v_effective_bpd": round((vb * 8.0) / (fp16_total_bytes / 4.0), 4),
                "compression_ratio_vs_fp16": round(fp16_total_bytes / float(tb), 4),
                "total_kv_mb": round(tb / (1024 * 1024), 4),
                "ppl": round(ppl_q, 4),
                "delta_ppl_vs_fp16": round(ppl_q - fp16_ppl, 4),
                "mean_kl_vs_fp16": round(float(np.mean(all_kl)), 6),
                "mean_k_cosine": round(float(np.mean(kcs)), 6),
                "mean_v_cosine": round(float(np.mean(vcs)), 6),
            }

        pf_r = raw["pinforge_quasiquant_v13_gpu"]
        for m in _HEAD_TO_HEAD_METHODS:
            if m == "pinforge_quasiquant_v13_gpu":
                continue
            bm_r = raw[m]
            summaries[m]["vs_pfv13_wilcoxon"] = {
                "p_nll_windows": _safe_wilcoxon(pf_r["win_nll"], bm_r["win_nll"]),
                "p_kl_windows": _safe_wilcoxon(pf_r["win_kl"], bm_r["win_kl"]),
                "p_nll_tokens": _safe_wilcoxon(pf_r["tok_nll"], bm_r["tok_nll"]),
                "p_kl_tokens": _safe_wilcoxon(pf_r["tok_kl"], bm_r["tok_kl"]),
            }
        wt2_by_bits[lbl] = summaries
        print(f"  [WT2 @ {lbl}] FP16 PPL={fp16_ppl:.4f}", flush=True)
        for m in ("fp16_oracle",) + _HEAD_TO_HEAD_METHODS:
            r = summaries[m]
            pv = r.get("vs_pfv13_wilcoxon", {}).get("p_kl_tokens")
            ps = "-" if pv is None else f"{pv:.2e}"
            print(
                f"    {m:28s} bpd={r['effective_bits_per_dim']:6.3f} "
                f"PPL={r['ppl']:8.4f} dPPL={r['delta_ppl_vs_fp16']:+7.4f} "
                f"KL={r['mean_kl_vs_fp16']:8.5f} p_tok={ps:>9s}",
                flush=True,
            )

    # Suite B: Exact same 4-Task RULER (48 live prompts)
    ruler_specs = build_ruler_suite_prompts(
        tok, wt2_text, n_per_task=n_ruler_per_task, seed=seed, haystack_tokens=ruler_haystack_tokens
    )
    print(f"\n[Head-to-Head Suite B] 4-Task RULER ({4 * n_ruler_per_task} live prompts)...", flush=True)
    ruler_samples: dict[str, list[Any]] = {}
    fp16_hits: dict[str, list[int]] = {}
    all_lens: list[int] = []
    from transformers.cache_utils import DynamicCache

    def _greedy_decode_from_kv(s: Any, k_l: list[np.ndarray], v_l: list[np.ndarray]) -> bool:
        c = DynamicCache()
        for li, (kn, vn) in enumerate(zip(k_l, v_l, strict=True)):
            c.update(
                torch.from_numpy(np.ascontiguousarray(kn, dtype=np.float16))[None].to(device),
                torch.from_numpy(np.ascontiguousarray(vn, dtype=np.float16))[None].to(device),
                li,
            )
        nxt = torch.argmax(s.first_logits[0, -1], dim=-1).view(1, 1)
        gen = [int(nxt.item())]
        with torch.no_grad():
            for _ in range(int(s.metadata["max_new_tokens"]) - 1):
                o = model(nxt, past_key_values=c, use_cache=True)
                nxt = torch.argmax(o.logits[0, -1], dim=-1).view(1, 1)
                tid = int(nxt.item())
                gen.append(tid)
                if tid == tok.eos_token_id:
                    break
        txt = tok.decode(gen, skip_special_tokens=True)
        return _check_ruler_hit(s.task, txt, str(s.metadata["target"]), list(s.metadata["distractors"]))

    for task_name, specs in ruler_specs.items():
        t_samples = []
        t_hits = []
        for sp in specs:
            ids = tok(sp["prompt"], return_tensors="pt").input_ids[0].tolist()
            all_lens.append(len(ids))
            s = _prefill_token_ids(
                model, device, ids, None, sample_id=sp["sample_id"], task=task_name,
                metadata={
                    "target": sp["target"], "distractors": sp["distractors"],
                    "depth_fraction": sp["depth_fraction"], "max_new_tokens": sp["max_new_tokens"],
                },
            )
            t_hits.append(1 if _greedy_decode_from_kv(s, s.k_layers, s.v_layers) else 0)
            t_samples.append(s)
        ruler_samples[task_name] = t_samples
        fp16_hits[task_name] = t_hits

    fp16_flat = [h for t in ruler_specs for h in fp16_hits[t]]
    ruler_by_bits: dict[str, Any] = {}
    for bits in (4, 2):
        lbl = f"{16 // bits}x_{bits}bit"
        m_flat: dict[str, list[int]] = {"fp16_oracle": list(fp16_flat)}
        m_task: dict[str, dict[str, list[int]]] = {
            "fp16_oracle": {t: list(fp16_hits[t]) for t in ruler_specs}
        }
        entry: dict[str, Any] = {
            "fp16_oracle": {
                "per_task": {
                    t: {"hits": int(sum(fp16_hits[t])), "n": len(fp16_hits[t]),
                        "accuracy": round(float(np.mean(fp16_hits[t])), 4)}
                    for t in ruler_specs
                },
                "overall_hits": int(sum(fp16_flat)),
                "overall_n": len(fp16_flat),
                "overall_accuracy": round(float(np.mean(fp16_flat)), 4),
            }
        }
        for method in _HEAD_TO_HEAD_METHODS:
            th_map: dict[str, list[int]] = {}
            flat_h: list[int] = []
            pt_sum: dict[str, Any] = {}
            for t_name, t_samples in ruler_samples.items():
                mh = []
                for s in t_samples:
                    kh, vh, _ = _compress_sample_v13(
                        s, method=method, bits=bits, seed=seed, device=device, compute_eff_cos=False
                    )
                    mh.append(1 if _greedy_decode_from_kv(s, kh, vh) else 0)
                th_map[t_name] = mh
                flat_h.extend(mh)
                pt_sum[t_name] = {
                    "hits": int(sum(mh)), "n": len(mh),
                    "accuracy": round(float(np.mean(mh)), 4), "hits_per_prompt": mh,
                }
            m_flat[method] = flat_h
            m_task[method] = th_map
            entry[method] = {
                "per_task": pt_sum,
                "overall_hits": int(sum(flat_h)),
                "overall_n": len(flat_h),
                "overall_accuracy": round(float(np.mean(flat_h)), 4),
            }
        for m in _HEAD_TO_HEAD_METHODS:
            if m == "pinforge_quasiquant_v13_gpu":
                continue
            entry[m]["vs_pfv13_mcnemar"] = {
                "overall": _exact_mcnemar(m_flat["pinforge_quasiquant_v13_gpu"], m_flat[m]),
                "per_task": {
                    t: _exact_mcnemar(m_task["pinforge_quasiquant_v13_gpu"][t], m_task[m][t])
                    for t in ruler_specs
                },
            }
        ruler_by_bits[lbl] = entry
        print(f"  [RULER @ {lbl}]", flush=True)
        for m in ("fp16_oracle",) + _HEAD_TO_HEAD_METHODS:
            em = entry[m]
            pt = em["per_task"]
            pm = em.get("vs_pfv13_mcnemar", {}).get("overall", {}).get("p")
            ps = "-" if pm is None else f"{pm:.4f}"
            print(
                f"    {m:28s} S={pt['ruler_s_niah']['hits']:2d} MK={pt['ruler_mk_niah']['hits']:2d} "
                f"VT={pt['ruler_vt']['hits']:2d} FWE={pt['ruler_fwe']['hits']:2d} "
                f"AVG={em['overall_hits']:2d}/{em['overall_n']} ({em['overall_accuracy']*100:5.1f}%) p={ps}",
                flush=True,
            )

    return {
        "suite_a_wikitext2": {
            "source": wt2_source_meta,
            "windowing": wt2_win_meta,
            "fp16_oracle_ppl": round(fp16_ppl, 4),
            "results_by_bit_width": wt2_by_bits,
        },
        "suite_b_ruler": {
            "tasks": list(ruler_specs.keys()),
            "n_prompts_per_task": n_ruler_per_task,
            "total_prompts": 4 * n_ruler_per_task,
            "min_prompt_tokens": int(min(all_lens)),
            "max_prompt_tokens": int(max(all_lens)),
            "mean_prompt_tokens": round(float(np.mean(all_lens)), 2),
            "results_by_bit_width": ruler_by_bits,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and seal PinForge v1.3 GPU KV-cache benchmark.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_WIKITEXT2_PARQUET))
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--residual-window", type=int, default=32)
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "kv_v13_gpu_results.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    tok, model, device = load_local_model(args.model_id, local_files_only=True)
    cfg = model.config
    wt2_text, wt2_source_meta = load_wikitext2_test_text(Path(args.parquet))
    wt2_ids = tok(wt2_text, add_special_tokens=False).input_ids

    print(
        f"=== PinForge v1.3 GPU-Native KV-Cache Suite ({args.model_id}, "
        f"{cfg.num_hidden_layers}L, {cfg.num_key_value_heads} KV heads, device={device}) ===",
        flush=True,
    )
    kernel_results = _run_kernel_parity_and_speed(model, device, wt2_ids, seed=args.seed)
    live_gen_results = _bench_live_generate(
        tok,
        model,
        device,
        wt2_ids,
        wt2_text,
        ctx_lengths=(512, 1024, 2048, 4096),
        gen_tokens=args.gen_tokens,
        residual_window=args.residual_window,
        seed=args.seed,
    )
    h2h_results = _eval_cont_and_ruler_v13(
        tok, model, device, wt2_text, wt2_source_meta, seed=args.seed
    )

    payload: dict[str, Any] = {
        "mission": "pinforge_v13_gpu_kvcache_sota",
        "codec_name": "PinForge-QuasiQuant-v1.3-GPU",
        "seed": int(args.seed),
        "model": {
            "model_id": args.model_id,
            "architecture": str(cfg.architectures[0]) if cfg.architectures else "unknown",
            "num_hidden_layers": int(cfg.num_hidden_layers),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
            "device": device,
            "dtype": "float16",
            "torch_version": torch.__version__,
            "local_files_only": True,
        },
        "kernel_parity_and_speed": kernel_results,
        "live_model_generate": live_gen_results,
        "kvquant_1pct_sparse_head_to_head": h2h_results,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }

    sealed = seal_ledger(payload, key_id="pinforge-kv-v13-gpu")
    assert verify_ledger(sealed), "Sealed kv_v13_gpu_results.json failed Ed25519/Merkle verification!"
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    print(f"\nSealed receipt written: {out_path} ({out_path.stat().st_size:,} B)", flush=True)
    print(f"Merkle root: {sealed['merkle_root']}", flush=True)
    print(f"Total elapsed: {payload['total_elapsed_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
