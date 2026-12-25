"""Deterministic test suite for PinForge v1.6.0."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from pinforge.compiler import (
    CandidateSpec,
    EvalResult,
    PinForgeCompiler,
    RosenbrockParetoMission,
    _pareto_frontier_records,
)
from pinforge.crypto import (
    generate_keypair,
    merkle_root,
    seal_ledger,
    sign,
    verify,
    verify_ledger,
    verify_ledger_report,
)
from pinforge.exterior import ExteriorMechanismMiner, mine_outside_mechanisms
from pinforge.missions.stim_qec import (
    StimQECMission,
    compile_stim_dem,
    decode_pinforge_cavity,
    decode_pymatching_corr,
    decode_pymatching_mwpm,
    run_live_stim_comparison,
)
from pinforge.missions.vector_quant import (
    VectorQuantMission,
    budget_bytes_for_ratio,
    make_synthetic_kv_dataset,
    run_live_quant_comparison,
)
from pinforge.server import create_server

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Crypto & Merkle tests
# ---------------------------------------------------------------------------


def test_ed25519_sign_verify_roundtrip() -> None:
    seed32, pub32 = generate_keypair()
    msg = b"pinforge-canonical-payload"
    sig = sign(seed32, msg)
    assert len(sig) == 64
    assert verify(pub32, msg, sig) is True
    assert verify(pub32, msg + b"!", sig) is False
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    assert verify(pub32, msg, bytes(bad_sig)) is False


def test_seal_and_verify_ledger_roundtrip_and_tamper() -> None:
    payload = {
        "mission": "unit_test",
        "ledger_entries": [
            {"seq": 0, "status": "baseline_val", "primary": 0.5},
            {"seq": 1, "status": "evaluated_feasible", "primary": 0.2},
        ],
        "summary": {"wins": 2},
    }
    sealed = seal_ledger(payload, key_id="pytest-key")
    report = verify_ledger_report(sealed)
    assert report["valid"] is True
    assert report["reasons"] == []
    assert verify_ledger(sealed) is True

    tampered = copy.deepcopy(sealed)
    tampered["summary"]["wins"] = 99
    t_report = verify_ledger_report(tampered)
    assert t_report["valid"] is False
    assert "payload_sha256_mismatch" in t_report["reasons"]
    assert "ed25519_signature_invalid" in t_report["reasons"]


def test_ledger_tamper_entry_breaks_merkle_root() -> None:
    sealed = seal_ledger(
        {
            "ledger_entries": [
                {"seq": 0, "val": 1},
                {"seq": 1, "val": 2},
            ]
        }
    )
    tampered = copy.deepcopy(sealed)
    tampered["ledger_entries"][0]["val"] = 999
    t_report = verify_ledger_report(tampered)
    assert t_report["valid"] is False
    assert "merkle_root_mismatch" in t_report["reasons"]


def test_ledger_rejects_wrong_expected_pubkey_and_pqc_sig() -> None:
    sealed = seal_ledger({"mission": "key_check", "x": 1})
    _, other_pub = generate_keypair()
    import base64

    other_b64 = base64.b64encode(other_pub).decode("ascii")
    res = verify_ledger_report(sealed, expected_pub_b64=other_b64)
    assert res["valid"] is False
    assert "public_key_mismatch" in res["reasons"]

    bad_pqc = copy.deepcopy(sealed)
    bad_pqc["crypto_envelope"]["pqc_sig"] = "fake"
    assert verify_ledger(bad_pqc) is False


def test_merkle_root_domain_separation_deterministic() -> None:
    a = "a" * 64
    b = "b" * 64
    assert merkle_root([a, b]) == merkle_root([a, b])
    assert merkle_root([a, b]) != merkle_root([b, a])
    assert len(merkle_root([])) == 64


# ---------------------------------------------------------------------------
# Exterior mechanism miner tests
# ---------------------------------------------------------------------------


def test_exterior_miner_builtin_fallback_disjoint() -> None:
    res = mine_outside_mechanisms(
        "quantum surface code syndrome decoder hypergraph",
        domain="quantum_error_correction",
        max_results=4,
        allow_parquet=False,
    )
    assert res["status"] == "ok"
    assert res["mode"] == "builtin_catalog"
    assert len(res["inspirations"]) >= 3
    for item in res["inspirations"]:
        assert item["author_overlap"] == 0
        assert item["category_overlap"] == 0
        assert not item["primary_category"].startswith("quant-ph")


def test_exterior_miner_handles_missing_parquet_path() -> None:
    miner = ExteriorMechanismMiner(parquet_path="/nonexistent/missing.parquet")
    res = miner.mine("vector quantization waterfilling", domain="vector_kv_compression", max_results=3)
    assert res["mode"] == "builtin_catalog"
    assert res["fallback_reason"] == "parquet_not_found"
    assert len(res["inspirations"]) >= 1


# ---------------------------------------------------------------------------
# PinForgeCompiler invariants
# ---------------------------------------------------------------------------


def test_pareto_frontier_non_dominance() -> None:
    records = [
        {"candidate_id": "a", "primary": 1.0, "secondary": 5.0, "feasible": True},
        {"candidate_id": "b", "primary": 2.0, "secondary": 2.0, "feasible": True},
        {"candidate_id": "dom", "primary": 2.5, "secondary": 6.0, "feasible": True},
        {"candidate_id": "inf", "primary": 0.1, "secondary": 0.1, "feasible": False},
    ]
    front = _pareto_frontier_records(
        records, higher_is_better=False, secondary_higher_is_better=False
    )
    ids = {r["candidate_id"] for r in front}
    assert ids == {"a", "b"}


def test_compiler_rosenbrock_single_shot_and_sealed() -> None:
    compiler = PinForgeCompiler(use_live_arxiv=False, ortho_corr_threshold=0.92)
    mission = RosenbrockParetoMission(n_val_instances=12, n_test_instances=20)
    report = compiler.forge(mission, n_generations=3, pop_size=5, seed=20261222)
    assert report.verify() is True
    assert report.summary["single_shot_test_invariant"] is True
    assert report.summary["test_eval_calls"] <= len(mission.baseline_specs()) + 1
    assert report.summary["pareto_frontier_size"] >= 1
    assert report.summary["overall_e_rank"] > 0.0
    assert report.summary["n_inspirations"] >= 1
    assert len(report.generation_stats) == 3
    assert report.winner_test["split"] == "test"


def test_compiler_single_shot_counts_exact_test_calls() -> None:
    class CountingMission(RosenbrockParetoMission):
        def __init__(self) -> None:
            super().__init__(n_val_instances=6, n_test_instances=8)
            self.test_calls = 0

        def evaluate(self, candidate: CandidateSpec, split: str = "val", seed: int = 0) -> EvalResult:
            if split == "test":
                self.test_calls += 1
            return super().evaluate(candidate, split=split, seed=seed)

    mission = CountingMission()
    compiler = PinForgeCompiler(use_live_arxiv=False)
    report = compiler.forge(mission, n_generations=2, pop_size=4, seed=7)
    assert mission.test_calls == report.summary["test_eval_calls"]
    assert mission.test_calls <= len(mission.baseline_specs()) + 1


def test_compiler_orthocascade_rejects_near_duplicate_clones() -> None:
    compiler = PinForgeCompiler(use_live_arxiv=False, ortho_corr_threshold=0.55)
    mission = RosenbrockParetoMission(n_val_instances=6, n_test_instances=8)
    report = compiler.forge(mission, n_generations=3, pop_size=6, seed=42)
    rejected = [e for e in report.ledger_entries if e["status"] == "rejected_ortho_clone"]
    assert len(rejected) == report.summary["total_rejected_ortho_clones"]
    assert len(rejected) >= 1


def test_compiler_report_save_and_reload_verify(tmp_path: Path) -> None:
    compiler = PinForgeCompiler(use_live_arxiv=False)
    report = compiler.forge(RosenbrockParetoMission(n_val_instances=6, n_test_instances=8), 2, 4, seed=11)
    out = tmp_path / "ledger.pinforge.json"
    saved = report.save(out)
    assert saved.is_file()
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert verify_ledger(loaded) is True


# ---------------------------------------------------------------------------
# Real Google Stim + PyMatching QEC tests
# ---------------------------------------------------------------------------


def test_live_google_stim_cavity_beats_pymatching_mwpm() -> None:
    res = run_live_stim_comparison(distance=5, p=0.005, shots=4000, seed=20261222)
    assert res["decomposable"] is True
    assert res["pymatching_mwpm"]["shots"] == 4000
    assert res["pinforge_cavity_mwpm"]["shots"] == 4000
    assert res["pinforge_cavity_mwpm"]["ler"] < res["pymatching_mwpm"]["ler"]
    assert res["vs_pymatching_mwpm"]["rel_ler_reduction_pct"] > 0.0
    min_conv = 0.90 if res["pinforge_cavity_mwpm"]["backend"] == "numba_parallel" else 0.70
    assert res["pinforge_cavity_mwpm"]["bp_convergence_rate"] > min_conv


def test_stim_qec_color_code_non_decomposable_runs_osd() -> None:
    dem = compile_stim_dem(5, 0.003, task="color_code:memory_xyz")
    assert dem.decomposable is False
    dets, obs = dem.circuit.compile_detector_sampler(seed=123).sample(200, separate_observables=True)
    preds, us, meta = decode_pinforge_cavity(
        dem,
        np.ascontiguousarray(dets, dtype=np.uint8),
        mechanism_family="cavity_relay_osd",
        params={"n_legs": 10, "leg0_iters": 16, "leg_iters": 16, "osd_cs_order": 8},
        seed=123,
    )
    assert preds.shape == (200,)
    assert us > 0.0
    assert meta["mechanism_family"] == "cavity_relay_osd"
    raw_err = float(np.mean(obs[:, 0] != 0))
    dec_err = float(np.mean(preds != obs[:, 0]))
    assert dec_err <= raw_err


def test_stim_qec_mission_interface_smoke() -> None:
    mission = StimQECMission(
        val_cells=((3, 0.005),),
        test_cells=((3, 0.005),),
        val_shots=500,
        test_shots=500,
    )
    bases = mission.baseline_specs()
    assert len(bases) == 3
    dem, dets, obs = None, None, None
    dem = compile_stim_dem(3, 0.005)
    dets_raw, obs_raw = dem.circuit.compile_detector_sampler(seed=9).sample(400, separate_observables=True)
    dets = np.ascontiguousarray(dets_raw, dtype=np.uint8)
    obs = np.ascontiguousarray(obs_raw[:, 0], dtype=np.uint8)
    mwpm_p, _ = decode_pymatching_mwpm(dem, dets)
    corr_p, _ = decode_pymatching_corr(dem, dets)
    assert mwpm_p.shape == obs.shape and corr_p.shape == obs.shape
    ev = mission.evaluate(bases[0], split="val", seed=9)
    assert ev.feasible is True


# ---------------------------------------------------------------------------
# Real VectorQuant compression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio,expected_bytes", [(8, 128), (16, 64), (32, 32)])
def test_vector_quant_exact_byte_budgets_and_beats_baselines(ratio: int, expected_bytes: int) -> None:
    assert budget_bytes_for_ratio(256, ratio) == expected_bytes
    res = run_live_quant_comparison(ratio=ratio, n_vectors=1200, seed=20261222, dim=256)
    assert res["budget_bytes"] == expected_bytes
    by_name = {r["method"]: r for r in res["results"]}
    for r in res["results"]:
        assert r["bytes_per_vec"] == expected_bytes
        assert r["feasible"] is True
    pf = by_name["pinforge_quasiquant"]
    assert pf["recall_at_10"] > by_name["sq_uniform"]["recall_at_10"]
    assert pf["recall_at_10"] > by_name["jl_proj"]["recall_at_10"]
    assert pf["ip_mse"] < by_name["sq_uniform"]["ip_mse"]
    assert pf["ip_mse"] < by_name["pca_sq8"]["ip_mse"]
    assert pf["ip_mse"] < by_name["jl_proj"]["ip_mse"]


def test_vector_quant_mission_compiler_roundtrip() -> None:
    ds = make_synthetic_kv_dataset(seed=99, n_train=400, n_val=80, n_test=120, n_corpus=400, dim=128)
    mission = VectorQuantMission(dataset=ds, ratio=16, seed=99, include_pq_baseline=False)
    report = PinForgeCompiler(use_live_arxiv=False).forge(mission, n_generations=2, pop_size=4, seed=99)
    assert report.verify() is True
    assert report.summary["single_shot_test_invariant"] is True
    assert report.winner_test["metrics"]["bytes_per_vec"] == 32


def test_sealed_vector_quant_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "vector_quant_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True
    tally = data["win_loss_tally_vs_baselines"]
    for baseline in ("sq_uniform", "pca_sq8", "pq_kmeans", "jl_proj"):
        assert tally[baseline]["r10_wins_sig"] == 9
        assert tally[baseline]["mse_wins_sig"] == 9


def test_sealed_stim_qec_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "stim_qec_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True
    summary = data["summary"]
    assert summary["total_shots"] == 1_200_000
    assert summary["wins_vs_pymatching_mwpm"] == 12
    assert summary["wins_vs_pymatching_corr"] == 12
    assert summary["wins_vs_naive_bp_mwpm"] == 12


def test_sealed_qec_v11_turbo_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "qec_v11_turbo_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True
    assert data["numba_cpp_exact_parity"]["verified"] is True
    gs = data["google_stim_v11_turbo"]["summary"]
    assert gs["total_shots"] == 510_000
    assert gs["num_cells"] == 12
    assert gs["ties_or_wins_vs_pymatching_corr"] == 12
    g144_ph = data["ibm_bb_qldpc"]["gross_144"]["phenomenological_r6"]["cells"]
    assert sum(c["pinforge_cavity_cpp"]["errors"] for c in g144_ph) == 0
    assert sum(c["pinforge_cavity_cpp"]["shots"] for c in g144_ph) == 40_000


def test_sealed_qwen_kvcache_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "qwen_kvcache_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True
    kv = data["qwen_kvcache"]
    assert kv["passkey_niah"]["8x_2bit"]["pinforge_quasiquant_kv"]["exact_hits"] == 20
    assert kv["passkey_niah"]["8x_2bit"]["kivi_per_channel_k"]["exact_hits"] == 16
    assert kv["passkey_niah"]["8x_2bit"]["uniform_per_token"]["exact_hits"] == 0
    assert data["live_vector_index_16x"]["n_vectors"] == 28_187


def test_sealed_qec_sota_v12_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "qec_sota_v12_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True

    tampered = copy.deepcopy(data)
    tampered["suite_b_gross144_r12_circuit"]["total_shots"] = 999999
    assert verify_ledger(tampered) is False

    gross_cells = data["suite_b_gross144_r12_circuit"]["cells"]
    assert len(gross_cells) == 4
    for cell in gross_cells:
        pf = cell["decoders"]["pinforge_cavity_osd_v12"]
        assert pf["exact_syndrome_rate"] == 1.0


def test_sealed_kv_sota_v12_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "kv_sota_v12_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True

    tampered = copy.deepcopy(data)
    tampered["results"]["diagnostics"]["k_layer0_mean_energy_frac"] = 0.0
    assert verify_ledger(tampered) is False

    ruler_2b = data["results"]["suite_b_ruler"]["results_by_bit_width"]["8x_2bit"]
    assert ruler_2b["pinforge_quasiquant_v12"]["overall_hits"] == 36
    assert ruler_2b["pinforge_quasiquant_v12"]["overall_n"] == 48
    assert ruler_2b["kivi_2024"]["overall_hits"] == 17
    assert ruler_2b["qjl_2025"]["overall_hits"] == 0


def test_sealed_qec_v13_sota_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "qec_v13_sota_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True

    tampered = copy.deepcopy(data)
    tampered["suite_1_gross144_r12_z"]["total_shots"] = 1
    assert verify_ledger(tampered) is False

    s1_cells = data["suite_1_gross144_r12_z"]["cells"]
    c4 = next(c for c in s1_cells if abs(c["p"] - 0.004) < 1e-9)
    assert c4["decoders"]["pinforge_v13_hq"]["errors"] == 130
    assert c4["decoders"]["pinforge_v13_hq"]["exact_syndrome_rate"] == 1.0
    assert c4["decoders"]["pinforge_v13_fast"]["exact_syndrome_rate"] == 1.0
    assert c4["speedups_1t"]["hq_vs_osd7"] > 4.0
    assert c4["speedups_1t"]["hq_vs_rb5"] > 2.0

    s2_cells = data["suite_2_gross144_r12_joint_xz"]["cells"]
    assert sum(c["decoders"]["pinforge_v13_fast"]["errors"] for c in s2_cells) == 0
    assert sum(c["decoders"]["pinforge_v13_fast"]["shots"] for c in s2_cells) == 1500
    assert len(data["suite_3_sinter_plugin_live"]["surface_d5_p0005"]["tasks"]) == 3


def test_sealed_qec_v14_prestige_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "qec_v14_prestige_results.json"
    assert path.is_file()
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    assert verify_ledger(data) is True

    # 1-byte raw JSON tamper rejection (mutate a single digit inside payload).
    needle = '"total_shots": 33000'
    assert needle in raw_text
    raw_tampered = json.loads(raw_text.replace(needle, '"total_shots": 33001', 1))
    assert verify_ledger(raw_tampered) is False

    s1 = data["suite_1_gross144_r12_z_loglog"]
    assert s1["total_shots"] == 33_000
    assert s1["sub_threshold_total_shots"] == 30_000
    s1_by_p = {round(float(c["p"]), 6): c for c in s1["cells"]}
    for p_sub in (0.002, 0.003, 0.004):
        cell = s1_by_p[p_sub]
        assert cell["shots"] == 10_000
        assert cell["decoders"]["pinforge_v13_hq"]["exact_syndrome_rate"] == 1.0
        assert cell["decoders"]["pinforge_v13_fast"]["exact_syndrome_rate"] == 1.0
    c5 = s1_by_p[0.005]
    assert c5["shots"] == 3_000
    assert c5["decoders"]["pinforge_v13_hq"]["exact_syndrome_rate"] == 1.0
    assert c5["decoders"]["pinforge_v13_fast"]["exact_syndrome_rate"] == 1.0

    c4 = s1_by_p[0.004]
    assert c4["decoders"]["pinforge_v13_hq"]["errors"] == 241
    assert c4["decoders"]["pinforge_v13_fast"]["errors"] == 380
    assert c4["decoders"]["ldpc_bp_osd7"]["errors"] == 431
    assert c4["decoders"]["ibm_relay_bp_s5"]["errors"] == 424
    assert c4["speedups_1t"]["hq_vs_osd7"] > 3.0
    assert c4["speedups_1t"]["hq_vs_rb5"] > 1.5
    assert s1["loglog_power_law_fits_sub_threshold"]["pinforge_v13_hq"]["r_squared"] > 0.99

    s2 = data["suite_2_gross144_r12_joint_xz_nonzero"]
    assert s2["total_shots"] == 2_000
    s2_by_p = {round(float(c["p"]), 6): c for c in s2["cells"]}
    for p_xz in (0.003, 0.004):
        cell = s2_by_p[p_xz]
        assert cell["shots"] == 1_000
        assert cell["n_det"] == 1_728
        assert cell["n_err"] == 67_608
        assert cell["decoders"]["pinforge_v13_hq"]["exact_syndrome_rate"] == 1.0
        assert cell["decoders"]["pinforge_v13_fast"]["exact_syndrome_rate"] == 1.0

    xz3 = s2_by_p[0.003]
    assert xz3["decoders"]["pinforge_v13_hq"]["errors"] == 1
    assert xz3["decoders"]["pinforge_v13_fast"]["errors"] == 1
    assert xz3["decoders"]["ibm_relay_bp_s1"]["errors"] == 3
    assert xz3["decoders"]["ldpc_bp_lsd0"]["errors"] == 126

    xz4 = s2_by_p[0.004]
    assert xz4["decoders"]["pinforge_v13_hq"]["errors"] == 4
    assert xz4["decoders"]["pinforge_v13_fast"]["errors"] == 7
    assert xz4["decoders"]["ibm_relay_bp_s1"]["errors"] == 83
    assert xz4["decoders"]["ldpc_bp_lsd0"]["errors"] == 517
    assert xz4["pairwise_mcnemar_hq"]["vs_ibm_relay_bp_s1"]["mcnemar"]["p_value"] < 1e-20
    assert xz4["pairwise_mcnemar_hq"]["vs_ldpc_bp_lsd0"]["mcnemar"]["p_value"] < 1e-150


def test_sealed_kv_v13_gpu_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "kv_v13_gpu_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True

    tampered = copy.deepcopy(data)
    tampered["kernel_parity_and_speed"]["context_tokens"] = 999
    assert verify_ledger(tampered) is False

    sp2 = data["kernel_parity_and_speed"]["speed_28l_1024tok"]["8x_2bit"]
    assert sp2["mlx_fused_metal_shader"]["speedup_vs_v12_cpu"] > 90.0
    cs4k = data["live_model_generate"]["context_scaling"]["4096"]
    assert cs4k["pinforge_2bit"]["compression_ratio_vs_fp16"] > 7.0
    assert data["live_model_generate"]["passkey_niah_live_generate"]["4096"]["pinforge_4bit"]["hits"] == 5
    r2 = data["kvquant_1pct_sparse_head_to_head"]["suite_b_ruler"]["results_by_bit_width"]["8x_2bit"]
    assert r2["pinforge_quasiquant_v13_gpu"]["overall_hits"] == 36
    assert r2["kvquant_1pct_sparse"]["overall_hits"] == 33


def test_sealed_kv_v13_7b_colab_benchmark_verifies() -> None:
    path = REPO_ROOT / "benchmarks" / "kv_v13_7b_colab_results.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_ledger(data) is True

    tampered = copy.deepcopy(data)
    tampered["gpu"] = "Tampered GPU"
    assert verify_ledger(tampered) is False

    assert data["triton_cuda_active"] is True
    assert data["triton_parity"]["2bit"]["packed_bytes_exact_match"] is True
    assert data["triton_parity"]["2bit"]["max_abs_diff"] == 0.0
    assert data["triton_parity"]["4bit"]["packed_bytes_exact_match"] is True
    assert data["triton_parity"]["4bit"]["max_abs_diff"] == 0.0
    assert data["passkey_niah_4k"]["pinforge_4bit"]["hits"] == 5
    assert data["passkey_niah_4k"]["pinforge_2bit"]["hits"] == 5
    r2 = data["results_by_context"]["4096"]["by_bit_width"]["8x_2bit"]
    assert r2["pinforge_quasiquant_v12"]["ppl"] < r2["kvquant_1pct_sparse"]["ppl"]
    r4 = data["results_by_context"]["4096"]["by_bit_width"]["4x_4bit"]
    assert r4["pinforge_quasiquant_v12"]["mean_kl_vs_fp16"] < r4["kvquant_1pct_sparse"]["mean_kl_vs_fp16"]


def test_colab_7b_notebook_valid_json_and_python_ast() -> None:
    import ast

    nb_path = REPO_ROOT / "notebooks" / "pinforge_kvcache_7b_sota_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 1
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        lines = [
            ln if not ln.lstrip().startswith(("!", "%")) else f"# magic: {ln}"
            for ln in src.splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"{nb_path.name}:cell_{idx}")


# ---------------------------------------------------------------------------
# Native C++17 QEC Turbo & IBM Bivariate Bicycle qLDPC tests
# ---------------------------------------------------------------------------


def test_native_cpp17_builds_and_matches_numba_parity() -> None:
    from pinforge.native import build_native, cpp_available

    lib_path = build_native(force=False)
    if not cpp_available():
        pytest.skip("No C++17 compiler available in environment")
    assert lib_path is not None and lib_path.is_file()

    dem = compile_stim_dem(3, 0.007)
    dets, _ = dem.circuit.compile_detector_sampler(seed=2026).sample(1000, separate_observables=True)
    dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
    params = {
        "n_legs": 20,
        "leg0_iters": 20,
        "leg_iters": 16,
        "max_solutions": 3,
        "scale": 0.88,
        "damping": 0.20,
        "gamma_low": -0.30,
        "gamma_high": 0.75,
        "energy_gate": 999.0,
        "dirty_eps": 0.10,
        "llr_clip": 30.0,
    }
    corr_p, _ = decode_pymatching_corr(dem, dets_u8)
    nb_p, _, nb_meta = decode_pinforge_cavity(
        dem, dets_u8, params=params, seed=2026, fallback_preds=corr_p, backend="numba"
    )
    cpp_p, _, cpp_meta = decode_pinforge_cavity(
        dem, dets_u8, params=params, seed=2026, fallback_preds=corr_p, backend="cpp", n_threads=4
    )
    assert cpp_meta["backend"].startswith("cpp17")
    if nb_meta["backend"] == "numba_parallel":
        assert int(np.sum(nb_p != cpp_p)) == 0
    else:
        # Without Numba, fallback runs single-leg flooding BP; verify close agreement (20-leg vs 1-leg).
        assert int(np.sum(nb_p != cpp_p)) <= 25
        assert cpp_meta["bp_convergence_rate"] >= 0.99


@pytest.mark.parametrize("code_name,expected_n,expected_rank", [("bb_72", 72, 30), ("gross_144", 144, 66)])
def test_ibm_bb_qldpc_css_algebra_and_cpp_decode(
    code_name: str, expected_n: int, expected_rank: int
) -> None:
    from pinforge.missions.qldpc_gross import build_bb_code, run_live_gross_code_comparison
    from pinforge.native import cpp_available

    code = build_bb_code(code_name)
    alg = code.check_commutation_and_symplectic()
    assert code.n == expected_n
    assert code.k == 12
    assert alg["hx_hz_comm_nnz"] == 0
    assert alg["hx_lz_nnz"] == 0
    assert alg["hz_lx_nnz"] == 0
    assert alg["symplectic_identity_ok"] is True
    assert alg["rank_X"] == expected_rank
    assert alg["rank_Z"] == expected_rank
    assert "ValueError" in code.pymatching_error

    if not cpp_available():
        pytest.skip("No C++17 compiler available for IBM BB qLDPC decoding")
    res = run_live_gross_code_comparison(code_name=code_name, p=0.03, shots=800, seed=20261222)
    assert res["pinforge_cavity_cpp"]["block_error_rate"] < res["naive_bp_cpp"]["block_error_rate"]
    assert res["pinforge_cavity_cpp"]["bp_convergence_rate"] >= 0.99


@pytest.mark.parametrize("code_name,rounds", [("bb_72", 6), ("gross_144", 12)])
def test_qldpc_circuit_depth7_noiseless_dem(code_name: str, rounds: int) -> None:
    from pinforge.missions.qldpc_circuit import compile_bb_circuit_dem, verify_bb_circuit_noiseless

    verif = verify_bb_circuit_noiseless(code_name, rounds=rounds, noiseless_shots=200)
    assert verif["num_observables"] == 12
    assert verif["noiseless_dem_errors"] == 0
    assert verif["noiseless_detector_flips"] == 0
    assert verif["noiseless_observable_flips"] == 0
    assert verif["deterministic_dem_ok"] is True
    assert verif["independent_logicals_ok"] is True

    dem = compile_bb_circuit_dem(code_name, p=0.003, rounds=rounds, sector="Z")
    assert dem.n_obs == 12
    assert dem.n_det > 0 and dem.n_err > 0
    assert dem.schedule_info["schedule_name"] == "seamforge-v03-opt"


def test_qldpc_v16_schedule_registry_and_defaults() -> None:
    from pinforge.missions.qldpc_circuit import (
        BLOCK_DEPTH7_SCHEDULE,
        DEFAULT_DEPTH7_SCHEDULE,
        DEPTH7_SCHEDULES,
        IBM_BRAVYI_NATURE2024_SCHEDULE,
        LEGACY_V15_DEPTH7_SCHEDULE,
        SEAMFORGE_V03_OPT_SCHEDULE,
        resolve_depth7_schedule,
        verify_depth7_schedule,
    )

    assert SEAMFORGE_V03_OPT_SCHEDULE == ((4, 3, 5), (6, 7, 2), (2, 1, 6), (3, 4, 5))
    assert IBM_BRAVYI_NATURE2024_SCHEDULE == ((6, 2, 7), (4, 3, 5), (3, 4, 5), (1, 6, 2))
    assert LEGACY_V15_DEPTH7_SCHEDULE == ((2, 4, 6), (3, 5, 7), (5, 3, 1), (6, 4, 2))
    assert DEFAULT_DEPTH7_SCHEDULE == SEAMFORGE_V03_OPT_SCHEDULE

    assert DEPTH7_SCHEDULES["seamforge-v03-opt"] == SEAMFORGE_V03_OPT_SCHEDULE
    assert DEPTH7_SCHEDULES["ibm-bravyi"] == IBM_BRAVYI_NATURE2024_SCHEDULE
    assert DEPTH7_SCHEDULES["legacy-v15"] == LEGACY_V15_DEPTH7_SCHEDULE
    assert DEPTH7_SCHEDULES["block"] == BLOCK_DEPTH7_SCHEDULE

    assert resolve_depth7_schedule("default") == ("seamforge-v03-opt", SEAMFORGE_V03_OPT_SCHEDULE)
    assert resolve_depth7_schedule("seamforge_v03_opt") == (
        "seamforge-v03-opt",
        SEAMFORGE_V03_OPT_SCHEDULE,
    )
    assert resolve_depth7_schedule("ibm-bravyi") == ("ibm-bravyi", IBM_BRAVYI_NATURE2024_SCHEDULE)
    assert resolve_depth7_schedule("legacy-v15") == ("legacy-v15", LEGACY_V15_DEPTH7_SCHEDULE)
    assert resolve_depth7_schedule(LEGACY_V15_DEPTH7_SCHEDULE) == (
        "legacy-v15",
        LEGACY_V15_DEPTH7_SCHEDULE,
    )

    with pytest.raises(ValueError, match="Unknown depth-7 BB schedule"):
        resolve_depth7_schedule("nonexistent-schedule")

    for name in ("seamforge-v03-opt", "ibm-bravyi", "legacy-v15", "block"):
        info = verify_depth7_schedule(name)
        assert info["valid"] is True
        assert info["schedule_name"] == name
        assert info["depth_cnot"] == 7
        assert info["pairwise_commutation_ok"] is True

    # Both SEAMFORGE_V03_OPT and IBM_BRAVYI_NATURE2024 have zero mid-circuit ancilla idle.
    for opt_name in ("seamforge-v03-opt", "ibm-bravyi"):
        info = verify_depth7_schedule(opt_name)
        assert info["x_idle_rounds"] == [1]
        assert info["z_idle_rounds"] == [7]


@pytest.mark.parametrize(
    "code_name,rounds,expected_k,expected_qubits",
    [
        ("bb_72", 6, 12, 144),
        ("bb_108", 6, 8, 216),
        ("gross_144", 6, 12, 288),
        ("two_gross_288", 4, 12, 576),
    ],
)
def test_seamforge_v03_opt_schedule_noiseless_across_bb_family(
    code_name: str, rounds: int, expected_k: int, expected_qubits: int
) -> None:
    from pinforge.missions.qldpc_circuit import (
        SEAMFORGE_V03_OPT_SCHEDULE,
        verify_bb_circuit_noiseless,
        verify_depth7_schedule,
    )

    sched_info = verify_depth7_schedule(SEAMFORGE_V03_OPT_SCHEDULE)
    assert sched_info["valid"] is True
    assert sched_info["schedule_name"] == "seamforge-v03-opt"
    assert sched_info["x_idle_rounds"] == [1]
    assert sched_info["z_idle_rounds"] == [7]

    verif = verify_bb_circuit_noiseless(
        code_name,
        rounds=rounds,
        schedule=SEAMFORGE_V03_OPT_SCHEDULE,
        noiseless_shots=100,
    )
    assert verif["schedule_name"] == "seamforge-v03-opt"
    assert verif["num_qubits"] == expected_qubits
    assert verif["num_observables"] == expected_k
    assert verif["noiseless_dem_errors"] == 0
    assert verif["noiseless_detector_flips"] == 0
    assert verif["noiseless_observable_flips"] == 0
    assert verif["hx_hz_comm_nnz"] == 0
    assert verif["hx_lz_nnz"] == 0
    assert verif["independent_logicals_ok"] is True
    assert verif["deterministic_dem_ok"] is True


def test_ibm_bravyi_and_legacy_v15_schedule_compatibility() -> None:
    from pinforge.missions.qldpc_circuit import (
        IBM_BRAVYI_NATURE2024_SCHEDULE,
        LEGACY_V15_DEPTH7_SCHEDULE,
        compile_bb_circuit_dem,
        verify_bb_circuit_noiseless,
    )

    # IBM Bravyi Nature 2024 schedule builds clean noiseless circuits.
    v_bravyi = verify_bb_circuit_noiseless(
        "bb_72", rounds=6, schedule=IBM_BRAVYI_NATURE2024_SCHEDULE, noiseless_shots=100
    )
    assert v_bravyi["schedule_name"] == "ibm-bravyi"
    assert v_bravyi["noiseless_detector_flips"] == 0
    assert v_bravyi["noiseless_observable_flips"] == 0

    # Legacy v1.5 schedule remains verbatim intact for Receipts #1-#12 reproducibility.
    v_legacy = verify_bb_circuit_noiseless(
        "bb_72", rounds=6, schedule="legacy-v15", noiseless_shots=100
    )
    assert v_legacy["schedule_name"] == "legacy-v15"
    assert v_legacy["noiseless_detector_flips"] == 0
    assert v_legacy["noiseless_observable_flips"] == 0

    dem_legacy = compile_bb_circuit_dem(
        "bb_72", p=0.003, rounds=6, sector="Z", schedule=LEGACY_V15_DEPTH7_SCHEDULE, verify_noiseless=False
    )
    assert dem_legacy.schedule_info["schedule_name"] == "legacy-v15"
    assert dem_legacy.n_det == 252
    assert dem_legacy.n_err > 0
    assert dem_legacy.n_obs == 12

    # All 12 sealed historical receipts remain valid under v1.6.0.
    for fname in (
        "stim_qec_results.json",
        "qec_v11_turbo_results.json",
        "qec_sota_v12_results.json",
        "qec_v13_sota_results.json",
        "qec_v14_prestige_results.json",
        "qec_v15_two_gross_results.json",
        "qwen_kvcache_results.json",
        "kv_sota_v12_results.json",
        "kv_v13_gpu_results.json",
        "kv_v13_7b_colab_results.json",
        "kv_v15_7b_bf16_a100_results.json",
        "vector_quant_results.json",
    ):
        receipt_path = REPO_ROOT / "benchmarks" / fname
        assert receipt_path.is_file(), f"Missing sealed receipt: {fname}"
        assert verify_ledger(json.loads(receipt_path.read_text(encoding="utf-8"))) is True


def test_native_cpp17_relay_bp_ensemble_osd_exact_syndrome() -> None:
    from pinforge.missions.qldpc_circuit import compile_bb_circuit_dem
    from pinforge.native import cpp_available, relay_bp_ensemble_osd_batch

    if not cpp_available():
        pytest.skip("No C++17 compiler available for v1.2 ensemble OSD kernel")
    dem = compile_bb_circuit_dem("bb_72", p=0.004, rounds=6, sector="Z")
    dets, _ = dem.circuit.compile_detector_sampler(seed=20261222).sample(120, separate_observables=True)
    dets_z = np.ascontiguousarray(dets[:, dem.detector_indices], dtype=np.uint8)
    out_mask, out_status, stats = relay_bp_ensemble_osd_batch(
        dets_z,
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        H_cols_bp=dem.H_cols_bp,
        base_order=dem.base_order,
        n_legs=24,
        leg0_iters=30,
        leg_iters=24,
        max_solutions=3,
        scale=0.90,
        damping=0.0,
        gamma0=0.10,
        gamma_low=-0.24,
        gamma_high=0.66,
        in_iter_mem=True,
        dirty_eps=0.05,
        use_osd_fallback=True,
        osd_cs_order=24,
        osd_cs_max_weight=4,
        osd_rank_mode=1,
        seed=20261222,
        n_threads=2,
    )
    assert out_mask.shape == (120,)
    assert np.all(out_status > 0)
    solved_total = (
        stats["n_trivial"] + stats["n_leg0_conv"] + stats["n_relay_conv"] + stats["n_osd_solved"]
    )
    assert solved_total == 120
    assert stats["n_osd_solved"] == stats["n_osd_called"]


def test_native_cpp17_relay_bp_ensemble_osd_v13_exact_syndrome() -> None:
    from pinforge.missions.qldpc_circuit import compile_bb_circuit_dem
    from pinforge.native import cpp_available, relay_bp_ensemble_osd_v13_batch

    if not cpp_available():
        pytest.skip("No C++17 compiler available for v1.3 ensemble OSD kernel")
    dem = compile_bb_circuit_dem("bb_72", p=0.004, rounds=6, sector="Z")
    dets, _ = dem.circuit.compile_detector_sampler(seed=20261222).sample(120, separate_observables=True)
    dets_z = np.ascontiguousarray(dets[:, dem.detector_indices], dtype=np.uint8)
    out_mask, out_status, stats = relay_bp_ensemble_osd_v13_batch(
        dets_z,
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        H_cols_bp=dem.H_cols_bp,
        base_order=dem.base_order,
        n_legs=40,
        leg0_iters=32,
        leg_iters=24,
        max_solutions=5,
        scale=1.0,
        damping=0.0,
        gamma0=0.10,
        gamma_low=-0.24,
        gamma_high=0.66,
        in_iter_mem=True,
        dirty_eps=0.05,
        use_osd_fallback=True,
        osd_cs_order=32,
        osd_cs_max_weight=4,
        osd_rank_mode=1,
        low_wt_thresh=24,
        conv0_extra_legs=6,
        seed=20261222,
        n_threads=2,
    )
    assert out_mask.shape == (120,)
    assert np.all(out_status > 0)
    solved_total = (
        stats["n_trivial"] + stats["n_leg0_conv"] + stats["n_relay_conv"] + stats["n_osd_solved"]
    )
    assert solved_total == 120
    assert stats["n_osd_solved"] == stats["n_osd_called"]
    assert stats["n_fast_exits"] >= 0


def test_lazy_top_level_exports_stay_light() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, pinforge; "
                "assert pinforge.__version__ == '1.6.0'; "
                "assert 'PinForgeKVCache' in pinforge.__all__; "
                "assert 'PinForgeSinterDecoder' in pinforge.__all__; "
                "assert 'torch' not in sys.modules; "
                "assert 'sinter' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sinter_decoder_live_collect() -> None:
    sinter = pytest.importorskip("sinter")
    stim = pytest.importorskip("stim")
    from pinforge.native import cpp_available
    from pinforge.sinter_decoder import PinForgeSinterDecoder

    if not cpp_available():
        pytest.skip("No C++17 compiler available for PinForgeSinterDecoder")
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.005,
        before_round_data_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )
    task = sinter.Task(circuit=circuit, json_metadata={"code": "surface_d3"})
    stats = sinter.collect(
        tasks=[task],
        decoders=["pinforge"],
        custom_decoders={"pinforge": PinForgeSinterDecoder(preset="fast")},
        num_workers=1,
        max_shots=200,
    )
    assert len(stats) == 1
    assert stats[0].shots == 200
    assert stats[0].discards == 0


@pytest.mark.parametrize("bits", [2, 4])
def test_triton_quasiquant_reference_parity(bits: int) -> None:
    pytest.importorskip("torch")
    from pinforge.kernels.triton_quasiquant import verify_triton_parity

    res = verify_triton_parity(heads=2, tokens=64, dim=128, bits=bits, device="cpu")
    assert res["parity_ok"] is True
    assert res["packed_bytes_exact_match"] is True
    assert res["max_abs_diff"] == 0.0


@pytest.mark.parametrize("bits,min_ratio", [(2, 4.0), (4, 2.5)])
def test_pinforge_kvcache_pure_cpu_tensor_packing(bits: int, min_ratio: float) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pinforge.kv_cache import PinForgeKVCache

    gen = torch.Generator(device="cpu").manual_seed(20261222)
    cache = PinForgeKVCache(bits=bits, residual_window=8, transform="fwht")
    k0 = torch.randn((1, 2, 64, 128), generator=gen, dtype=torch.float16)
    v0 = torch.randn((1, 2, 64, 128), generator=gen, dtype=torch.float16)
    ko, vo = cache.update(k0, v0, layer_idx=0)
    assert ko.shape == k0.shape and vo.shape == v0.shape
    assert cache.get_seq_length(0) == 64

    # Decode 10 single tokens to cross residual_window=8 and verify flush packing.
    for _ in range(10):
        kd = torch.randn((1, 2, 1, 128), generator=gen, dtype=torch.float16)
        vd = torch.randn((1, 2, 1, 128), generator=gen, dtype=torch.float16)
        ko, vo = cache.update(kd, vd, layer_idx=0)
    assert ko.shape == (1, 2, 74, 128) and vo.shape == (1, 2, 74, 128)
    assert cache.get_seq_length(0) == 74

    mem = cache.memory_breakdown()
    assert mem["total_bytes"] < mem["fp16_equiv_bytes"] / min_ratio
    assert mem["packed_k_bytes"] > 0 and mem["packed_v_bytes"] > 0
    assert mem["packed_tokens"] == 72
    assert mem["tail_tokens"] == 2
    assert mem["total_tokens"] == 74
    assert mem["compression_ratio_vs_fp16"] > min_ratio


def test_optional_local_qwen_and_live_index() -> None:
    from pinforge.live_index import CompressedVectorIndex, default_index_path

    idx_path = default_index_path(16)
    if not idx_path.is_file():
        pytest.skip("Local compressed .pfidx index not built on this machine")
    idx = CompressedVectorIndex.load(idx_path, ratio=16)
    st = idx.stats()
    assert st["n_vectors"] == 28_187
    qvec = np.zeros(idx.dim, dtype=np.float32)
    qvec[0] = 1.0
    hits, ms = idx.search_vector(qvec, top_k=5)
    assert len(hits) == 5
    assert ms >= 0.0


# ---------------------------------------------------------------------------
# Live HTTP API Server tests (ephemeral port)
# ---------------------------------------------------------------------------


@pytest.fixture()
def studio_url():
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), json.loads(err.read().decode("utf-8"))


def test_server_serves_studio_html_and_health(studio_url: str) -> None:
    with urllib.request.urlopen(f"{studio_url}/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
        assert resp.status == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert "PinForge Studio" in html
        assert "https://" not in html  # zero external CDNs or remote links

    status, headers, health = _http_json(f"{studio_url}/api/health")
    assert status == 200
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert health["version"] == "1.6.0"
    assert "cpp_native_ready" in health
    assert "gross_code_ready" in health
    assert "sinter_plugin_ready" in health
    assert health["qwen_results_ready"] is True
    assert health["qec_sota_ready"] is True
    assert health["kv_sota_ready"] is True
    assert health["qec_v13_ready"] is True
    assert health["qec_v14_prestige_ready"] is True
    assert health["qec_v15_two_gross_ready"] is True
    assert health["kv_gpu_results_ready"] is True
    assert health["kv_7b_bf16_a100_ready"] is True
    assert "papers_ready" in health
    assert "live_index_ready" in health
    assert health["sealed_benchmarks_available"]["vector_quant"] is True
    assert health["sealed_benchmarks_available"]["qec_v11_turbo"] is True
    assert health["sealed_benchmarks_available"]["qwen_kvcache"] is True
    assert health["sealed_benchmarks_available"]["qec_sota_v12"] is True
    assert health["sealed_benchmarks_available"]["kv_sota_v12"] is True
    assert health["sealed_benchmarks_available"]["qec_v13_sota"] is True
    assert health["sealed_benchmarks_available"]["qec_v14_prestige"] is True
    assert health["sealed_benchmarks_available"]["qec_v15_two_gross"] is True
    assert health["sealed_benchmarks_available"]["kv_v13_gpu"] is True
    assert health["sealed_benchmarks_available"]["kv_v13_7b_colab"] is True
    assert health["sealed_benchmarks_available"]["kv_v15_7b_bf16_a100"] is True


def test_server_sealed_results_and_verify_ledger(studio_url: str) -> None:
    status, _, sealed = _http_json(f"{studio_url}/api/sealed-results")
    assert status == 200
    assert sealed["version"] == "1.6.0"
    for key in (
        "stim_qec",
        "vector_quant",
        "qec_v11_turbo",
        "qwen_kvcache",
        "qec_sota_v12",
        "kv_sota_v12",
        "qec_v13_sota",
        "qec_v14_prestige",
        "qec_v15_two_gross",
        "kv_v13_gpu",
        "kv_v13_7b_colab",
        "kv_v15_7b_bf16_a100",
    ):
        assert sealed[key]["available"] is True
        assert sealed[key]["verification"]["valid"] is True

    rep = sealed["vector_quant"]["report"]
    st_ok, _, ok = _http_json(f"{studio_url}/api/verify-ledger", {"report": rep})
    assert st_ok == 200 and ok["valid"] is True

    bad = copy.deepcopy(rep)
    bad["cells"][0]["budget_bytes"] = 999
    st_bad, _, fail = _http_json(f"{studio_url}/api/verify-ledger", {"report": bad})
    assert st_bad == 200 and fail["valid"] is False


def test_server_papers_allowlist_and_serving(studio_url: str) -> None:
    for bad_name in ("../pyproject.toml", "secret.pdf", "pinforge_qec_sota.tex"):
        req = urllib.request.Request(f"{studio_url}/papers/{bad_name}")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                assert resp.status == 404
        except urllib.error.HTTPError as err:
            assert err.code == 404

    for pdf_name in ("pinforge_qec_sota.pdf", "pinforge_kvcache_sota.pdf"):
        pdf_path = REPO_ROOT / "papers" / pdf_name
        req = urllib.request.Request(f"{studio_url}/papers/{pdf_name}")
        if pdf_path.is_file():
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read()
                assert resp.status == 200
                assert resp.headers.get("Content-Type") == "application/pdf"
                assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                assert body.startswith(b"%PDF-")
        else:
            try:
                with urllib.request.urlopen(req, timeout=10):
                    pytest.fail("Expected 404 when paper PDF is absent")
            except urllib.error.HTTPError as err:
                assert err.code == 404


def test_server_live_quant_qec_forge_endpoints(studio_url: str) -> None:
    st_vq, _, vq = _http_json(f"{studio_url}/api/quant-live", {"ratio": 16, "n_vectors": 600, "dim": 128})
    assert st_vq == 200
    assert vq["budget_bytes"] == 32

    st_q, _, qec = _http_json(
        f"{studio_url}/api/qec-live",
        {
            "distance": 3,
            "p": 0.005,
            "shots": 1000,
            "seed": 42,
            "include_naive_bp": False,
            "backend": "auto",
            "turbo_fastpath": True,
        },
    )
    assert st_q == 200
    assert qec["pinforge_cavity_mwpm"]["shots"] == 1000
    assert "vs_pymatching_mwpm" in qec

    st_q9, _, qec9 = _http_json(
        f"{studio_url}/api/qec-live",
        {
            "distance": 9,
            "p": 0.005,
            "shots": 9000,  # should clamp to 5000 for d=9
            "seed": 42,
            "include_naive_bp": False,
            "backend": "auto",
            "turbo_fastpath": True,
        },
    )
    assert st_q9 == 200
    assert qec9["distance"] == 9
    assert qec9["shots"] == 5000

    st_f, _, forge = _http_json(
        f"{studio_url}/api/forge-live",
        {"mission": "rosenbrock", "n_generations": 2, "pop_size": 4, "use_live_arxiv": False},
    )
    assert st_f == 200
    assert verify_ledger(forge) is True

    st_err, _, err = _http_json(f"{studio_url}/api/forge-live", {"mission": "unknown_mission"})
    assert st_err == 400 and "error" in err


def test_server_gross_live_and_search_endpoints(studio_url: str) -> None:
    from pinforge.native import cpp_available

    if cpp_available():
        st_g, _, gross = _http_json(
            f"{studio_url}/api/gross-live",
            {"code_name": "gross_144", "p": 0.03, "shots": 600, "seed": 20261222},
        )
        assert st_g == 200
        assert gross["code"] == "gross_144"
        assert gross["shots"] == 600
        assert gross["pinforge_cavity_cpp"]["block_error_rate"] < gross["naive_bp_cpp"]["block_error_rate"]
    else:
        st_g, _, gross = _http_json(
            f"{studio_url}/api/gross-live",
            {"code_name": "gross_144", "p": 0.03, "shots": 600},
        )
        assert st_g == 503

    st_s_bad, _, _ = _http_json(f"{studio_url}/api/search-index", {"query": "   "})
    assert st_s_bad == 400

    from pinforge.live_index import default_index_path

    if not default_index_path(16).is_file():
        st_s, _, body = _http_json(
            f"{studio_url}/api/search-index", {"query": "quantum error correction", "top_k": 3}
        )
        assert st_s == 503 and body["available"] is False


# ---------------------------------------------------------------------------
# CLI subprocess tests
# ---------------------------------------------------------------------------


def test_cli_missions_and_verify_ledger(tmp_path: Path) -> None:
    p_m = subprocess.run(
        [sys.executable, "-m", "pinforge.cli", "missions", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_m.returncode == 0
    info = json.loads(p_m.stdout)
    assert info["version"] == "1.6.0"

    out_path = tmp_path / "cli_report.json"
    p_f = subprocess.run(
        [
            sys.executable,
            "-m",
            "pinforge.cli",
            "forge",
            "--mission",
            "rosenbrock",
            "--generations",
            "2",
            "--pop-size",
            "4",
            "--no-arxiv",
            "--out",
            str(out_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_f.returncode == 0
    assert out_path.is_file()

    p_ok = subprocess.run(
        [sys.executable, "-m", "pinforge.cli", "verify-ledger", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ok.returncode == 0 and "VALID" in p_ok.stdout

    tampered = json.loads(out_path.read_text(encoding="utf-8"))
    tampered["summary"]["winner_test_primary"] = -999.0
    bad_path = tmp_path / "cli_tampered.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    p_bad = subprocess.run(
        [sys.executable, "-m", "pinforge.cli", "verify-ledger", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode == 1 and "INVALID" in p_bad.stdout


def test_cli_verify_gross_and_qec_cpp_turbo() -> None:
    from pinforge.native import cpp_available

    if not cpp_available():
        pytest.skip("No C++17 compiler available for CLI C++17 tests")

    p_g = subprocess.run(
        [
            sys.executable,
            "-m",
            "pinforge.cli",
            "verify-gross",
            "--code",
            "gross_144",
            "--p",
            "0.03",
            "--shots",
            "600",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_g.returncode == 0
    g_data = json.loads(p_g.stdout)
    assert g_data["code"] == "gross_144"
    assert g_data["shots"] == 600
    assert g_data["pinforge_cavity_cpp"]["block_error_rate"] < g_data["naive_bp_cpp"]["block_error_rate"]

    p_q = subprocess.run(
        [
            sys.executable,
            "-m",
            "pinforge.cli",
            "verify-qec",
            "--backend",
            "cpp",
            "--turbo",
            "--distance",
            "5",
            "--p",
            "0.005",
            "--shots",
            "1000",
            "--skip-naive-bp",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_q.returncode == 0
    q_data = json.loads(p_q.stdout)
    assert q_data["turbo_fastpath"] is True
    assert q_data["pinforge_cavity_mwpm"]["backend"].startswith("cpp17_turbo")

    for sched_name in ("seamforge-v03-opt", "legacy-v15"):
        p_c = subprocess.run(
            [
                sys.executable,
                "-m",
                "pinforge.cli",
                "verify-gross",
                "--code",
                "bb_72",
                "--noise-model",
                "circuit",
                "--schedule",
                sched_name,
                "--p",
                "0.003",
                "--rounds",
                "6",
                "--shots",
                "60",
                "--seed",
                "20261222",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_c.returncode == 0, p_c.stderr
        c_data = json.loads(p_c.stdout)
        assert c_data["schedule_name"] == sched_name
        assert c_data["noiseless_verification"]["noiseless_detector_flips"] == 0
        assert c_data["noiseless_verification"]["noiseless_observable_flips"] == 0
        assert c_data["pinforge_cavity_cpp"]["exact_syndrome_rate"] == 1.0


def test_pinforge_kv_cache_transformers_v5_signatures() -> None:
    """Verify PinForgeKVCache accepts both transformers 4.x and 5.x update/get_mask_sizes calls."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pinforge.kv_cache import PinForgeKVCache

    cache = PinForgeKVCache(bits=2, residual_window=8, use_triton=False)
    assert cache.get_max_length() == -1
    k = torch.randn((1, 2, 16, 64), dtype=torch.float16)
    v = torch.randn((1, 2, 16, 64), dtype=torch.float16)
    # Transformers 5.x calls cache.update(..., kwargs={...})
    k_out, v_out = cache.update(k, v, 0, kwargs={"cache_position": torch.arange(16)})
    assert k_out.shape == k.shape and v_out.shape == v.shape
    assert cache.layers[0].get_max_length() == -1
    assert cache.layers[0].get_mask_sizes(1) == (17, 0)
    assert cache.layers[0].get_mask_sizes(query_length=1) == (17, 0)
    assert cache.layers[0].get_mask_sizes(torch.tensor([16])) == (17, 0)
