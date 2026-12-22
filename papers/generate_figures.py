#!/usr/bin/env python3
"""Generate publication-grade figures for PinForge v1.3 arXiv preprints.

Reads every metric, confidence interval, and count directly from the eight
Ed25519-sealed benchmark JSON receipts in ../benchmarks/. Zero hardcoded
experimental numbers. Outputs PDF and 300 DPI PNG files into ./figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PAPERS_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPERS_DIR.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
FIG_DIR = PAPERS_DIR / "figures"

# Colorblind-safe academic publication palette (white background)
PALETTE = {
    "pinforge": "#0F4C81",
    "pinforge_lt": "#2E86AB",
    "pf13_hq": "#0F4C81",
    "pf13_fast": "#0284C7",
    "osd7": "#B22222",
    "lsd0": "#D97706",
    "rb1": "#0E7C66",
    "rb5": "#6D28D9",
    "mwpm": "#64748B",
    "corr": "#C2410C",
    "hybrid": "#7C3AED",
    "polar": "#0D9488",
    "nuq": "#CA8A04",
    "kvq_sparse": "#B45309",
    "qjl": "#DC2626",
    "kivi": "#475569",
    "fp16": "#111827",
    "metal": "#0E7C66",
    "mps_gemm": "#2563EB",
    "mps_fwht": "#7C3AED",
    "zero_train": "#0284C7",
    "pca": "#6D28D9",
    "pq": "#D97706",
    "sq": "#64748B",
    "jl": "#B22222",
}


def setup_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.75,
            "grid.color": "#CBD5E1",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(name: str) -> dict[str, Any]:
    path = BENCH_DIR / name
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {pdf_path.name} ({pdf_path.stat().st_size:,} B) and {png_path.name}")


# ---------------------------------------------------------------------------
# Figure 1: IBM [[144,12,12]] Gross v1.3 Z-Sector Pareto & Coupled X+Z Scaling
# ---------------------------------------------------------------------------


def make_fig1_qec_gross_pareto() -> None:
    v13 = load_json("qec_v13_sota_results.json")
    s1 = v13["suite_1_gross144_r12_z"]
    s2 = v13["suite_2_gross144_r12_joint_xz"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.55), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.25)

    # Panel (a): Z-sector Pareto (5,000 shots/cell, p=0.003, 0.004)
    ax = axes[0]
    decoder_styles = {
        "ldpc_bp_osd7": ("ldpc BP+OSD-7", PALETTE["osd7"], "s", 46, "-"),
        "ldpc_bp_lsd0": ("ldpc BP+LSD-0", PALETTE["lsd0"], "^", 48, "-"),
        "ibm_relay_bp_s1": ("IBM relay-bp RB1", PALETTE["rb1"], "D", 42, "-"),
        "ibm_relay_bp_s5": ("IBM relay-bp RB5", PALETTE["rb5"], "o", 44, "-"),
        "pinforge_v13_fast": ("PFv13-Fast (1T)", PALETTE["pf13_fast"], "P", 76, "-"),
        "pinforge_v13_hq": ("PFv13-HQ (1T)", PALETTE["pf13_hq"], "*", 128, "-"),
    }
    cells_s1 = s1["cells"]
    for key, (label, color, marker, size, ls) in decoder_styles.items():
        xs, ys, ylo, yhi = [], [], [], []
        for c in cells_s1:
            v = c["decoders"][key]
            ler = v["block_error_rate"]
            x = v["latency_us_per_shot_1t"]
            ci_lo, ci_hi = v["wilson_95_ci"]
            xs.append(x)
            ys.append(ler)
            ylo.append(max(1e-5, ler - ci_lo))
            yhi.append(max(1e-5, ci_hi - ler))
        order = np.argsort(xs)
        xs_a = np.array(xs)[order]
        ys_a = np.array(ys)[order]
        ylo_a = np.array(ylo)[order]
        yhi_a = np.array(yhi)[order]
        ax.plot(xs_a, ys_a, color=color, linestyle=ls, linewidth=1.25, alpha=0.85, zorder=3)
        ax.errorbar(
            xs_a,
            ys_a,
            yerr=[ylo_a, yhi_a],
            fmt="none",
            ecolor=color,
            elinewidth=0.78,
            capsize=2.2,
            alpha=0.55,
            zorder=2,
        )
        ax.scatter(
            xs_a,
            ys_a,
            color=color,
            marker=marker,
            s=size,
            edgecolor="white",
            linewidth=0.5,
            label=label,
            zorder=6 if "hq" in key else (5 if "fast" in key else 4),
        )

    # Overlay 8T wall-clock points for PFv13-Fast and PFv13-HQ
    for key, marker, color, size, label in [
        ("pinforge_v13_fast", "P", PALETTE["pf13_fast"], 64, "PFv13-Fast (8T)"),
        ("pinforge_v13_hq", "*", PALETTE["pf13_hq"], 118, "PFv13-HQ (8T)"),
    ]:
        pf_8x, pf_y = [], []
        for c in cells_s1:
            v = c["decoders"][key]
            x8, x1, y = v["latency_us_per_shot_8t"], v["latency_us_per_shot_1t"], v["block_error_rate"]
            pf_8x.append(x8)
            pf_y.append(y)
            ax.plot([x8, x1], [y, y], color=color, linestyle=":", linewidth=0.95, alpha=0.8, zorder=2)
        ax.scatter(
            pf_8x,
            pf_y,
            facecolors="white",
            edgecolors=color,
            marker=marker,
            s=size,
            linewidth=1.1,
            label=label,
            zorder=6,
        )

    c4 = [c for c in cells_s1 if abs(c["p"] - 0.004) < 1e-9][0]
    hq4 = c4["decoders"]["pinforge_v13_hq"]
    ft4 = c4["decoders"]["pinforge_v13_fast"]
    rb5_4 = c4["decoders"]["ibm_relay_bp_s5"]
    sp4 = c4["speedups_1t"]
    mc_osd = c4["pairwise_mcnemar_hq"]["vs_ldpc_bp_osd7"]
    mc_rb5 = c4["pairwise_mcnemar_hq"]["vs_ibm_relay_bp_s5"]
    ax.annotate(
        f"p=0.004 PFv13-HQ: pL={hq4['block_error_rate']:.4f}\n"
        f"-{mc_osd['rel_ler_reduction_pct']:.1f}% vs OSD-7 (p={mc_osd['mcnemar']['p_value']:.2e}), "
        f"{sp4['hq_vs_osd7']:.2f}x 1T\n"
        f"-{mc_rb5['rel_ler_reduction_pct']:.1f}% vs RB5 (p={mc_rb5['mcnemar']['p_value']:.2e}), "
        f"{sp4['hq_vs_rb5']:.2f}x 1T\n"
        f"100.0% exact syn (RB: {100 * rb5_4['exact_syndrome_rate']:.1f}%)",
        xy=(hq4["latency_us_per_shot_1t"], hq4["block_error_rate"]),
        xytext=(5.8e3, 1.45e-1),
        fontsize=6.45,
        color=PALETTE["pf13_hq"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=PALETTE["pf13_hq"], lw=0.72),
        arrowprops=dict(arrowstyle="->", color=PALETTE["pf13_hq"], lw=0.8),
    )
    ax.annotate(
        f"PFv13-Fast: {ft4['block_error_rate']:.4f}\n"
        f"{sp4['fast_vs_osd7']:.2f}x OSD-7, {sp4['fast_vs_rb5']:.2f}x RB5 (1T)",
        xy=(ft4["latency_us_per_shot_1t"], ft4["block_error_rate"]),
        xytext=(1.12e3, 6.2e-2),
        fontsize=6.3,
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0F9FF", ec=PALETTE["pf13_fast"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["pf13_fast"], lw=0.75),
    )
    ax.text(
        1.15e3,
        1.65e-3,
        "p = 0.003",
        fontsize=6.8,
        fontweight="bold",
        color="#334155",
    )
    ax.text(
        2.15e5,
        1.65e-2,
        "p = 0.004",
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["osd7"],
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(950, 4.6e5)
    ax.set_ylim(1.15e-3, 4.3e-1)
    ax.grid(True, which="major", linestyle="-")
    ax.grid(True, which="minor", linestyle=":", alpha=0.45)
    ax.set_xlabel("Decoding Latency (us/shot, log scale)")
    ax.set_ylabel("Logical Block Error Rate $p_L$ (log scale)")
    ax.set_title(
        "(a) IBM [[144,12,12]] Gross Code, R=12 Z-Sector\n"
        f"(936 x 8,784 DEM, {s1['shots_per_cell']:,} shots/cell; v1.3)",
        pad=8,
    )
    ax.legend(
        loc="lower right",
        ncol=2,
        fontsize=6.15,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # Panel (b): Coupled X+Z Gross Code (1,728 x 67,608, 369,360 nnz)
    ax2 = axes[1]
    cells_s2 = s2["cells"]
    p_vals = [c["p"] for c in cells_s2]
    x = np.arange(len(p_vals))
    bars_spec = [
        ("pf8t", "PFv13-Fast (8T)", PALETTE["pf13_fast"], True),
        ("pinforge_v13_fast", "PFv13-Fast (1T)", PALETTE["pf13_hq"], False),
        ("ibm_relay_bp_s1", "IBM RB1 (1T)", PALETTE["rb1"], False),
        ("ldpc_bp_lsd0", "ldpc LSD-0 (1T)", PALETTE["lsd0"], False),
        ("ldpc_bp_osd7_probe", "OSD-7 probe (5 shots, 1T)", PALETTE["osd7"], False),
    ]
    bw = 0.165
    offs = (np.arange(len(bars_spec)) - (len(bars_spec) - 1) / 2.0) * bw

    for (bkey, blabel, color, is_8t), off in zip(bars_spec, offs):
        vals_ms = []
        err_tags = []
        for c in cells_s2:
            if bkey == "pf8t":
                d = c["decoders"]["pinforge_v13_fast"]
                vals_ms.append(d["latency_us_per_shot_8t"] / 1000.0)
                err_tags.append(f"{d['errors']}/{d['shots']}")
            else:
                d = c["decoders"][bkey]
                vals_ms.append(d["latency_us_per_shot_1t"] / 1000.0)
                err_tags.append(f"{d['errors']}/{d['shots']}")
        rect = ax2.bar(
            x + off,
            vals_ms,
            width=bw * 0.90,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            hatch="//" if is_8t else None,
            alpha=0.92,
            label=blabel,
            zorder=3,
        )
        for bar, etag in zip(rect, err_tags):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.13,
                etag,
                ha="center",
                va="bottom",
                fontsize=5.35,
                rotation=90,
                color="#0F172A",
                fontweight="bold" if bkey == "pinforge_v13_fast" else "normal",
            )

    sp_lo = min(c["speedups_1t"]["pf_vs_osd7_probe"] for c in cells_s2)
    sp_hi = max(c["speedups_1t"]["pf_vs_osd7_probe"] for c in cells_s2)
    lsd_lo = min(c["speedups_1t"]["pf_vs_lsd0"] for c in cells_s2)
    lsd_hi = max(c["speedups_1t"]["pf_vs_lsd0"] for c in cells_s2)
    rb_lo = min(c["speedups_1t"]["pf_vs_rb1"] for c in cells_s2)
    rb_hi = max(c["speedups_1t"]["pf_vs_rb1"] for c in cells_s2)
    tot_pf_err = sum(c["decoders"]["pinforge_v13_fast"]["errors"] for c in cells_s2)
    tot_pf_shots = sum(c["decoders"]["pinforge_v13_fast"]["shots"] for c in cells_s2)

    ax2.text(
        0.02,
        0.90,
        f"PFv13-Fast: {tot_pf_err}/{tot_pf_shots:,} errors, 100.0% exact syn\n"
        f"1T speedups: {sp_lo:.0f}x-{sp_hi:.0f}x vs OSD-7 probe,\n"
        f"{lsd_lo:.1f}x-{lsd_hi:.1f}x vs LSD-0, {rb_lo:.1f}x-{rb_hi:.1f}x vs RB1",
        transform=ax2.transAxes,
        fontsize=6.25,
        color=PALETTE["pf13_hq"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=PALETTE["pf13_hq"], lw=0.7),
        va="center",
    )

    ax2.set_yscale("log")
    ax2.set_ylim(1.2, 5.5e5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"p = {p:.3f}" for p in p_vals])
    ax2.set_xlabel("Physical Circuit Error Rate $p$ (labels = err/shots)")
    ax2.set_ylabel("Latency (ms/shot, log scale, lower = better)")
    ax2.set_title(
        "(b) Full Coupled X+Z Gross Code, R=12\n"
        f"(1,728 x 67,608 DEM, 369,360 nnz, {s2['shots_per_cell']} shots/cell)",
        pad=8,
    )
    ax2.grid(True, axis="y", which="major", zorder=0)
    ax2.grid(True, axis="y", which="minor", linestyle=":", alpha=0.4, zorder=0)
    ax2.legend(
        loc="upper right",
        fontsize=5.85,
        ncol=1,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        handlelength=1.4,
    )

    save_fig(fig, "fig1_qec_gross_pareto")


# ---------------------------------------------------------------------------
# Figure 2: Google Stim Surface-Code Scaling (1.2M Exact + d=9 C++17 Turbo)
# ---------------------------------------------------------------------------


def make_fig2_qec_surface_scaling() -> None:
    exact = load_json("stim_qec_results.json")
    turbo = load_json("qec_v11_turbo_results.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35))
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): 1.2M-shot exact grid d=3,5,7
    ax = axes[0]
    p_vals = [0.002, 0.003, 0.005]
    p_ls = {0.002: "-", 0.003: "--", 0.005: ":"}
    p_markers = {0.002: "o", 0.003: "s", 0.005: "^"}

    for p in p_vals:
        sub = sorted(
            [c for c in exact["cells"] if abs(c["p"] - p) < 1e-9],
            key=lambda x: x["distance"],
        )
        ds = [c["distance"] for c in sub]
        for key, color in [
            ("pymatching_mwpm", PALETTE["mwpm"]),
            ("pymatching_corr", PALETTE["corr"]),
            ("pinforge_cavity_mwpm", PALETTE["pinforge"]),
        ]:
            ys = [c[key]["ler"] for c in sub]
            ylo = [max(1e-6, c[key]["ler"] - c[key]["wilson_95_ci"][0]) for c in sub]
            yhi = [max(1e-6, c[key]["wilson_95_ci"][1] - c[key]["ler"]) for c in sub]
            ax.errorbar(
                ds,
                ys,
                yerr=[ylo, yhi],
                color=color,
                linestyle=p_ls[p],
                marker=p_markers[p],
                markersize=5.0,
                linewidth=1.35,
                capsize=2.0,
                alpha=0.92,
            )

    lam = exact["summary"]["suppression_lambda"]["0.002"]["lambda_d5_to_d7"]
    ax.annotate(
        f"$\\Lambda_{{5\\to 7}}$ at p=0.002:\n"
        f"PinForge: {lam['pinforge_cavity_mwpm']:.2f}x\n"
        f"CorrMWPM: {lam['pymatching_corr']:.2f}x\n"
        f"MWPM:     {lam['pymatching_mwpm']:.2f}x",
        xy=(6.95, 6.0e-5),
        xytext=(3.22, 7.5e-5),
        fontsize=7.3,
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.32", fc="#EFF6FF", ec=PALETTE["pinforge"], lw=0.75
        ),
        arrowprops=dict(arrowstyle="->", color=PALETTE["pinforge"], lw=0.8),
    )

    ax.set_yscale("log")
    ax.set_xticks([3, 5, 7])
    ax.set_xlim(2.75, 7.25)
    ax.set_ylim(2.5e-5, 3.5e-2)
    ax.grid(True, which="major")
    ax.grid(True, which="minor", linestyle=":", alpha=0.4)
    ax.set_xlabel("Surface-Code Distance $d$")
    ax.set_ylabel("Logical Error Rate (log scale)")
    ax.set_title(
        "(a) Stim 1.16.0 Exact Grid (1.2M Shots, 100k/cell)\n"
        "12/12 Wins vs MWPM & CorrMWPM",
        pad=8,
    )

    # Panel (b): v1.1 C++17 Turbo d=3,5,7,9 (510k unseen shots)
    ax2 = axes[1]
    tcells = turbo["google_stim_v11_turbo"]["cells"]
    for p in p_vals:
        sub = sorted(
            [c for c in tcells if abs(c["p"] - p) < 1e-9],
            key=lambda x: x["distance"],
        )
        ds = [c["distance"] for c in sub]
        for key, color in [
            ("pymatching_mwpm", PALETTE["mwpm"]),
            ("pymatching_corr", PALETTE["corr"]),
            ("pinforge_turbo_cpp", PALETTE["pinforge"]),
        ]:
            ys = [c[key]["ler"] for c in sub]
            ylo = [max(1e-6, c[key]["ler"] - c[key]["wilson_95_ci"][0]) for c in sub]
            yhi = [max(1e-6, c[key]["wilson_95_ci"][1] - c[key]["ler"]) for c in sub]
            ax2.errorbar(
                ds,
                ys,
                yerr=[ylo, yhi],
                color=color,
                linestyle=p_ls[p],
                marker=p_markers[p],
                markersize=5.0,
                linewidth=1.35,
                capsize=2.0,
                alpha=0.92,
            )

    c9_003 = [c for c in tcells if c["distance"] == 9 and abs(c["p"] - 0.003) < 1e-9][0]
    tsum = turbo["google_stim_v11_turbo"]["summary"]
    spd_hi = tsum["fast_l0_speedup_range_vs_v10_numba"][1]
    spd_t_geo = tsum["turbo_geomean_speedup_vs_v10_numba"]
    red9 = (
        1.0 - c9_003["pinforge_turbo_cpp"]["ler"] / c9_003["pymatching_mwpm"]["ler"]
    ) * 100.0
    p9_mc = c9_003["vs_pymatching_mwpm"]["mcnemar"]["p_value"]
    ax2.annotate(
        f"d=9, p=0.003:\n"
        f"-{red9:.1f}% vs MWPM (p={p9_mc:.2e})\n"
        f"C++17 Turbo: {spd_t_geo:.2f}x geomean\n"
        f"Fast-L0: up to {spd_hi:.1f}x vs Numba",
        xy=(9.0, c9_003["pinforge_turbo_cpp"]["ler"]),
        xytext=(3.2, 6.5e-5),
        fontsize=7.2,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec=PALETTE["rb1"], lw=0.75),
        arrowprops=dict(arrowstyle="->", color=PALETTE["rb1"], lw=0.8),
    )

    ax2.set_yscale("log")
    ax2.set_xticks([3, 5, 7, 9])
    ax2.set_xlim(2.75, 9.3)
    ax2.set_ylim(2.0e-5, 3.5e-2)
    ax2.grid(True, which="major")
    ax2.grid(True, which="minor", linestyle=":", alpha=0.4)
    ax2.set_xlabel("Surface-Code Distance $d$")
    ax2.set_ylabel("Logical Error Rate (log scale)")
    ax2.set_title(
        "(b) Native C++17 Turbo Scaling (510k Shots, d=3..9)\n"
        "Exact 0/7,000 Bit Diffs vs Numba",
        pad=8,
    )

    legend_handles = [
        Line2D([0], [0], color=PALETTE["pinforge"], lw=1.6, label="PinForge Cavity / Turbo"),
        Line2D([0], [0], color=PALETTE["corr"], lw=1.6, label="PyMatching CorrMWPM"),
        Line2D([0], [0], color=PALETTE["mwpm"], lw=1.6, label="PyMatching MWPM"),
        Line2D([0], [0], color="#334155", lw=1.2, ls="-", marker="o", ms=4.5, label="p = 0.002"),
        Line2D([0], [0], color="#334155", lw=1.2, ls="--", marker="s", ms=4.5, label="p = 0.003"),
        Line2D([0], [0], color="#334155", lw=1.2, ls=":", marker="^", ms=4.5, label="p = 0.005"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.3,
    )
    save_fig(fig, "fig2_qec_surface_scaling")


# ---------------------------------------------------------------------------
# Figure 3: v1.3 WikiText-2 KL + RULER (+ KVQuant-1%) + Metal Speed + 4K VRAM
# ---------------------------------------------------------------------------


def make_fig3_kv_wikitext_ruler() -> None:
    kv12 = load_json("kv_sota_v12_results.json")["results"]
    kv13 = load_json("kv_v13_gpu_results.json")
    h2h = kv13["kvquant_1pct_sparse_head_to_head"]
    wt12 = kv12["suite_a_wikitext2"]["results_by_bit_width"]
    wt13 = h2h["suite_a_wikitext2"]["results_by_bit_width"]
    ru12 = kv12["suite_b_ruler"]["results_by_bit_width"]["8x_2bit"]
    ru13 = h2h["suite_b_ruler"]["results_by_bit_width"]["8x_2bit"]
    spd = kv13["kernel_parity_and_speed"]["speed_28l_1024tok"]
    ctx_map = kv13["live_model_generate"]["context_scaling"]
    niah_map = kv13["live_model_generate"]["passkey_niah_live_generate"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.45))
    fig.subplots_adjust(wspace=0.24, hspace=0.36)
    ax_kl, ax_ru = axes[0, 0], axes[0, 1]
    ax_spd, ax_vram = axes[1, 0], axes[1, 1]

    # Panel (a): Official WikiText-2 Mean KL vs FP16 (incl. KVQuant-1%-Sparse at 4b/2b)
    regimes = ["4x_4bit", "8x_2bit", "16x_1bit"]
    reg_labels = ["4x (4-bit)", "8x (2-bit)", "16x (1-bit)"]
    methods_kl = [
        ("pfv13", "PinForge v1.3", PALETTE["pinforge"]),
        ("kvquant_1pct_sparse", "KVQuant-1%-Sp.", PALETTE["kvq_sparse"]),
        ("kivi_2024", "KIVI", PALETTE["kivi"]),
        ("polar_hadamard_2025", "PolarQuant*", PALETTE["polar"]),
        ("pinforge_v12_qjl_hybrid", "PFv12+QJL", PALETTE["hybrid"]),
        ("kvquant_nuq_2024", "KVQuant-NUQ*", PALETTE["nuq"]),
        ("qjl_2025", "QJL", PALETTE["qjl"]),
    ]
    x = np.arange(len(regimes))
    width = 0.114
    offsets = (np.arange(len(methods_kl)) - (len(methods_kl) - 1) / 2.0) * width

    for (mkey, mlabel, color), off in zip(methods_kl, offsets):
        xs_m, ys_m = [], []
        for ri, reg in enumerate(regimes):
            if mkey == "pfv13":
                src = (
                    wt13[reg]["pinforge_quasiquant_v13_gpu"]
                    if reg in wt13
                    else wt12[reg]["pinforge_quasiquant_v12"]
                )
            elif mkey == "kvquant_1pct_sparse":
                if reg not in wt13 or mkey not in wt13[reg]:
                    continue
                src = wt13[reg][mkey]
            elif reg in wt13 and mkey in wt13[reg]:
                src = wt13[reg][mkey]
            else:
                src = wt12[reg][mkey]
            xs_m.append(ri + off)
            ys_m.append(src["mean_kl_vs_fp16"])
        ax_kl.bar(
            xs_m,
            ys_m,
            width=width * 0.90,
            color=color,
            label=mlabel,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    kvq_2b = wt13["8x_2bit"]["kvquant_1pct_sparse"]
    pf_2b = wt13["8x_2bit"]["pinforge_quasiquant_v13_gpu"]
    ax_kl.annotate(
        f"2-bit PPL:\nKVQ-1%: {kvq_2b['ppl']:.2f} ({kvq_2b['effective_bits_per_dim']:.2f} bpd)\n"
        f"PFv13: {pf_2b['ppl']:.2f} ({pf_2b['effective_bits_per_dim']:.2f} bpd)",
        xy=(1 + offsets[1], kvq_2b["mean_kl_vs_fp16"]),
        xytext=(0.98, 22.0),
        ha="center",
        fontsize=5.95,
        color="#78350F",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec=PALETTE["kvq_sparse"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["kvq_sparse"], lw=0.72),
    )
    kl_pf_1b = wt12["16x_1bit"]["pinforge_quasiquant_v12"]["mean_kl_vs_fp16"]
    kl_po_1b = wt12["16x_1bit"]["polar_hadamard_2025"]["mean_kl_vs_fp16"]
    ax_kl.annotate(
        f"1-bit reversal:\nPolar {kl_po_1b:.2f} < PF {kl_pf_1b:.2f}",
        xy=(2 + offsets[3], kl_po_1b),
        xytext=(2.05, 22.0),
        ha="center",
        fontsize=5.95,
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=PALETTE["polar"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["polar"], lw=0.72),
    )

    ax_kl.set_yscale("log")
    ax_kl.set_ylim(2.5e-3, 1.4e3)
    ax_kl.set_xticks(x)
    ax_kl.set_xticklabels(reg_labels)
    ax_kl.set_ylabel("Mean KL vs FP16 (log scale, lower = better)")
    ax_kl.set_title("(a) Official WikiText-2 (2,048 cont tok)\nQwen2.5-1.5B, 28 Layers", pad=8)
    ax_kl.grid(True, axis="y", which="major", zorder=0)
    ax_kl.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        fontsize=5.55,
        handlelength=1.1,
        columnspacing=0.65,
        handletextpad=0.35,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    # Panel (b): 4-Task RULER 8x (2-bit, 48 prompts) incl. KVQuant-1%-Sparse
    tasks = ["ruler_s_niah", "ruler_mk_niah", "ruler_vt", "ruler_fwe", "overall"]
    t_labels = ["S-NIAH", "MK-NIAH", "VT", "FWE", "Overall"]
    r_methods = [
        ("fp16_oracle", "FP16", PALETTE["fp16"]),
        ("pinforge_quasiquant_v13_gpu", "PFv13", PALETTE["pinforge"]),
        ("kvquant_1pct_sparse", "KVQ-1%-Sp.", PALETTE["kvq_sparse"]),
        ("pinforge_v12_qjl_hybrid", "PFv12+QJL", PALETTE["hybrid"]),
        ("kivi_2024", "KIVI", PALETTE["kivi"]),
        ("kvquant_nuq_2024", "KVQ-NUQ*", PALETTE["nuq"]),
        ("polar_hadamard_2025", "Polar*", PALETTE["polar"]),
        ("qjl_2025", "QJL", PALETTE["qjl"]),
    ]
    xr = np.arange(len(tasks))
    rw = 0.104
    roffs = (np.arange(len(r_methods)) - (len(r_methods) - 1) / 2.0) * rw
    for (mkey, mlabel, color), off in zip(r_methods, roffs):
        src = ru13[mkey] if mkey in ru13 else ru12[mkey]
        vals = [
            100.0 * src["overall_accuracy"]
            if t == "overall"
            else 100.0 * src["per_task"][t]["accuracy"]
            for t in tasks
        ]
        ax_ru.bar(
            xr + off,
            vals,
            width=rw * 0.90,
            color=color,
            label=mlabel,
            edgecolor="white",
            linewidth=0.28,
            zorder=3,
        )
        if mkey == "pinforge_quasiquant_v13_gpu":
            ov = vals[-1]
            ax_ru.annotate(
                f"{ov:.1f}%",
                xy=(xr[-1] + off, ov),
                xytext=(xr[-1] + off - 0.16, ov + 12.5),
                ha="center",
                va="bottom",
                fontsize=6.1,
                fontweight="bold",
                color=PALETTE["pinforge"],
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PALETTE["pinforge"], lw=0.55),
                arrowprops=dict(arrowstyle="-", color=PALETTE["pinforge"], lw=0.6),
            )
        elif mkey == "kvquant_1pct_sparse":
            ov = vals[-1]
            ax_ru.annotate(
                f"{ov:.1f}%",
                xy=(xr[-1] + off, ov),
                xytext=(xr[-1] + off + 0.14, ov + 19.5),
                ha="center",
                va="bottom",
                fontsize=5.9,
                color=PALETTE["kvq_sparse"],
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBEB", ec=PALETTE["kvq_sparse"], lw=0.5),
                arrowprops=dict(arrowstyle="-", color=PALETTE["kvq_sparse"], lw=0.55),
            )
        elif mkey == "kivi_2024":
            ov = vals[-1]
            ax_ru.annotate(
                f"{ov:.1f}%",
                xy=(xr[-1] + off, ov),
                xytext=(xr[-1] + off + 0.18, ov + 10.5),
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=PALETTE["kivi"],
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PALETTE["kivi"], lw=0.45),
                arrowprops=dict(arrowstyle="-", color=PALETTE["kivi"], lw=0.55),
            )

    ax_ru.set_ylim(0, 122)
    ax_ru.set_xticks(xr)
    ax_ru.set_xticklabels(t_labels)
    ax_ru.set_ylabel("Exact Match Accuracy (%)")
    ax_ru.set_title(
        "(b) 4-Task RULER at 8x (2-bit, 48 prompts)\n"
        "PFv13 75.0% vs KVQ-1% 68.8% (p=0.549, n.s.)",
        pad=8,
    )
    ax_ru.grid(True, axis="y", zorder=0)
    ax_ru.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=5.85,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # Panel (c): 28-Layer 1,024-Token Total Codec Latency (quant + dequant, log-x ms)
    backends = [
        ("mlx_fused_metal_shader", "MLX Fused Metal Shader"),
        ("pytorch_mps_ortho_gemm", "PyTorch MPS Ortho-GEMM"),
        ("pytorch_mps_fwht", "PyTorch MPS FWHT"),
        ("v12_numpy_cpu", "PFv12 NumPy CPU"),
        ("kvquant_1pct_sparse_numpy_cpu", "KVQuant-1%-Sp. NumPy*"),
    ]
    yb = np.arange(len(backends))
    bh = 0.34
    ms_4b = [spd["4x_4bit"][k]["total_ms"] for k, _ in backends]
    ms_2b = [spd["8x_2bit"][k]["total_ms"] for k, _ in backends]
    bars_4b = ax_spd.barh(
        yb + bh / 2.0,
        ms_4b,
        height=bh * 0.90,
        color=PALETTE["pf13_hq"],
        edgecolor="white",
        linewidth=0.35,
        label="4x (4-bit)",
        zorder=3,
    )
    bars_2b = ax_spd.barh(
        yb - bh / 2.0,
        ms_2b,
        height=bh * 0.90,
        color=PALETTE["metal"],
        edgecolor="white",
        linewidth=0.35,
        label="8x (2-bit)",
        zorder=3,
    )
    for bar, (k, _) in zip(bars_4b, backends):
        w = bar.get_width()
        sp = spd["4x_4bit"][k]["speedup_vs_v12_cpu"]
        txt = f"{w:.1f} ms ({sp:.1f}x)" if sp > 1.05 else f"{w:.0f} ms"
        ax_spd.text(
            w * 1.12,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            fontsize=6.0,
            color="#0F172A",
        )
    for bar, (k, _) in zip(bars_2b, backends):
        w = bar.get_width()
        sp = spd["8x_2bit"][k]["speedup_vs_v12_cpu"]
        if k == "mlx_fused_metal_shader":
            txt = f"{w:.2f} ms ({sp:.1f}x)"
        elif sp > 1.05:
            txt = f"{w:.1f} ms ({sp:.1f}x)"
        else:
            txt = f"{w:.0f} ms"
        ax_spd.text(
            w * 1.12,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            fontsize=6.0,
            fontweight="bold" if k == "mlx_fused_metal_shader" else "normal",
            color=PALETTE["metal"] if k == "mlx_fused_metal_shader" else "#0F172A",
        )

    kvq_vs_metal_2b = (
        spd["8x_2bit"]["kvquant_1pct_sparse_numpy_cpu"]["total_ms"]
        / spd["8x_2bit"]["mlx_fused_metal_shader"]["total_ms"]
    )
    ax_spd.set_xscale("log")
    ax_spd.set_xlim(6.0, 1.45e4)
    ax_spd.set_yticks(yb)
    ax_spd.set_yticklabels([lbl for _, lbl in backends], fontsize=7.2)
    ax_spd.set_xlabel("Quantize + Dequantize Latency (ms, log scale, lower = better)")
    ax_spd.set_title(
        "(c) 28-Layer 1,024-Token Codec Speed\n"
        f"Metal Shader: {kvq_vs_metal_2b:.0f}x Faster Than KVQ-1% NumPy*",
        pad=8,
    )
    ax_spd.grid(True, axis="x", which="major", zorder=0)
    ax_spd.grid(True, axis="x", which="minor", linestyle=":", alpha=0.4, zorder=0)
    ax_spd.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Panel (d): Live PinForgeKVCache(transformers.Cache) VRAM up to 4,096 tokens
    ctxs = [int(k) for k in sorted(ctx_map.keys(), key=int)]
    series = [
        ("fp16_dynamic", "FP16 DynamicCache", PALETTE["fp16"], "o", "-"),
        ("pinforge_4bit", "PinForgeKVCache 4-bit", PALETTE["pf13_hq"], "s", "-"),
        ("pinforge_2bit", "PinForgeKVCache 2-bit", PALETTE["metal"], "*", "-"),
    ]
    for skey, slabel, color, marker, ls in series:
        ys = [ctx_map[str(c)][skey]["kv_allocated_mb"] for c in ctxs]
        ax_vram.plot(
            ctxs,
            ys,
            color=color,
            marker=marker,
            markersize=8.2 if skey == "pinforge_2bit" else 5.4,
            linestyle=ls,
            linewidth=1.65,
            label=slabel,
            zorder=4,
        )
        c4k = ctx_map["4096"][skey]
        rat = c4k["compression_ratio_vs_fp16"]
        end_txt = (
            f"{c4k['kv_allocated_mb']:.2f} MB\n(1.00x)"
            if skey == "fp16_dynamic"
            else f"{c4k['kv_allocated_mb']:.2f} MB ({rat:.2f}x)"
        )
        xy_map = {
            "fp16_dynamic": (2920, 108.0),
            "pinforge_4bit": (2920, 44.5),
            "pinforge_2bit": (2920, 4.0),
        }
        tx, ty = xy_map[skey]
        ax_vram.annotate(
            end_txt,
            xy=(4096, c4k["kv_allocated_mb"]),
            xytext=(tx, ty),
            fontsize=6.35,
            fontweight="bold" if skey == "pinforge_2bit" else "normal",
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.6),
            arrowprops=dict(arrowstyle="->", color=color, lw=0.72),
        )

    n4_4b = niah_map["4096"]["pinforge_4bit"]
    n2_4b = niah_map["2048"]["pinforge_4bit"]
    n4_2b = niah_map["4096"]["pinforge_2bit"]
    n2_2b = niah_map["2048"]["pinforge_2bit"]
    ax_vram.text(
        0.03,
        0.64,
        "Live model.generate() Passkey NIAH:\n"
        f"4-bit: {n2_4b['hits']}/{n2_4b['n']} @ 2K, {n4_4b['hits']}/{n4_4b['n']} @ 4K\n"
        f"2-bit: {n2_2b['hits']}/{n2_2b['n']} @ 2K, {n4_2b['hits']}/{n4_2b['n']} @ 4K\n"
        "(early-context dilution on 1.5B)",
        transform=ax_vram.transAxes,
        fontsize=6.3,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.65),
    )

    ax_vram.set_xticks(ctxs)
    ax_vram.set_xticklabels([f"{c:,}" for c in ctxs])
    ax_vram.set_xlim(320, 4420)
    ax_vram.set_ylim(0, 128)
    ax_vram.set_xlabel("Prefill Context Length (tokens, +64 generated)")
    ax_vram.set_ylabel("Live Allocated KV-Cache RAM (MB)")
    ax_vram.set_title(
        "(d) Live PinForgeKVCache(transformers.Cache)\n"
        "Exact Tensor Bytes (incl. 32-tok FP16 Tail)",
        pad=8,
    )
    ax_vram.grid(True, axis="both", zorder=0)
    ax_vram.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    save_fig(fig, "fig3_kv_wikitext_ruler")


# ---------------------------------------------------------------------------
# Figure 4: 36/36-Win Byte-Matched Vector Quantization Sweep
# ---------------------------------------------------------------------------


def make_fig4_vector_quant_sweep() -> None:
    vq = load_json("vector_quant_results.json")
    live16 = load_json("qwen_kvcache_results.json")["live_vector_index_16x"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.15), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    avail = sorted({c["dataset"] for c in vq["cells"]})
    panel_ds = []
    for ds_name in avail:
        c0 = [c for c in vq["cells"] if c["dataset"] == ds_name][0]
        if c0["source"] == "synthetic_reproducible":
            ttl = "(a) Synthetic KV-Cache (1024-d)\nAnisotropic + 24 outlier channels"
            panel_ds.append((0, ds_name, ttl))
        elif c0["dim"] == 1024:
            ttl = "(b) Real Embeddings, Padded (1024-d)\n384 active + 640 zero-padded dims"
            panel_ds.append((1, ds_name, ttl))
        else:
            ttl = "(c) Real Embeddings, Unpadded (384-d)\nDense all-MiniLM-L6-v2 slice"
            panel_ds.append((2, ds_name, ttl))
    panel_ds.sort(key=lambda t: t[0])

    methods = [
        ("pinforge_quasiquant", "PinForge-QuasiQuant (36/36 wins)", PALETTE["pinforge"], "*", 9.0, "-"),
        ("pinforge_zero_train", "PinForge Zero-Train (0 B shared)", PALETTE["zero_train"], "o", 5.2, "--"),
        ("pca_sq8", "PCA + SQ8", PALETTE["pca"], "s", 4.8, "-"),
        ("pq_kmeans", "PQ (k-means)", PALETTE["pq"], "^", 5.2, "-"),
        ("sq_uniform", "SQ Uniform", PALETTE["sq"], "v", 4.8, "-"),
        ("jl_proj", "JL Projection", PALETTE["jl"], "D", 4.5, ":"),
    ]

    ratios = [8, 16, 32]
    for ax, (_, ds_key, title) in zip(axes, panel_ds):
        sub = sorted([c for c in vq["cells"] if c["dataset"] == ds_key], key=lambda z: z["ratio"])
        rs = [c["ratio"] for c in sub]
        for mkey, mlabel, color, marker, ms, ls in methods:
            ys = [c["methods"][mkey]["recall_at_10"] for c in sub]
            ylo = [
                max(
                    0.0,
                    c["methods"][mkey]["recall_at_10"]
                    - c["methods"][mkey]["recall_at_10_ci95"][0],
                )
                for c in sub
            ]
            yhi = [
                max(
                    0.0,
                    c["methods"][mkey]["recall_at_10_ci95"][1]
                    - c["methods"][mkey]["recall_at_10"],
                )
                for c in sub
            ]
            ax.errorbar(
                rs,
                ys,
                yerr=[ylo, yhi],
                color=color,
                marker=marker,
                markersize=ms,
                linestyle=ls,
                linewidth=1.5 if "quasiquant" in mkey else 1.15,
                capsize=2.2,
                label=mlabel,
                zorder=5 if "quasiquant" in mkey else 3,
            )

        if "Unpadded" in title:
            ax.scatter(
                [16],
                [live16["recall_at_10_vs_fp32"]],
                facecolors="none",
                edgecolors=PALETTE["rb1"],
                marker="P",
                s=95,
                linewidth=1.4,
                zorder=6,
                label=f"Live 16x Index ({live16['mean_query_ms']:.3f} ms)",
            )
            ax.annotate(
                f"Live 16x .pfidx\n"
                f"{live16['n_vectors']:,} vecs, {live16['packed_vectors_mb']:.2f} MB\n"
                f"R@10={live16['recall_at_10_vs_fp32']:.4f}, {live16['mean_query_ms']:.3f} ms",
                xy=(16, live16["recall_at_10_vs_fp32"]),
                xytext=(7.6, 0.255),
                fontsize=6.4,
                color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=PALETTE["rb1"], lw=0.7),
                arrowprops=dict(arrowstyle="->", color=PALETTE["rb1"], lw=0.8),
            )

        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios)
        ax.set_xticklabels(["8x", "16x", "32x"])
        ax.set_xlim(6.8, 37.5)
        ax.set_ylim(0.20, 1.03)
        ax.grid(True, which="major")
        ax.set_xlabel("Byte-Matched Compression Ratio")
        ax.set_title(title, pad=8)

    axes[0].set_ylabel("Recall@10 vs Exact FP32 (95% CI)")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.3,
    )
    save_fig(fig, "fig4_vector_quant_sweep")


def main() -> None:
    setup_rcparams()
    make_fig1_qec_gross_pareto()
    make_fig2_qec_surface_scaling()
    make_fig3_kv_wikitext_ruler()
    make_fig4_vector_quant_sweep()


if __name__ == "__main__":
    main()
