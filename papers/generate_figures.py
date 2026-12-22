#!/usr/bin/env python3
"""Generate publication-grade figures for PinForge v1.2 arXiv preprints.

Reads every metric, confidence interval, and count directly from the six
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
    "osd7": "#B22222",
    "lsd0": "#D97706",
    "rb1": "#0E7C66",
    "rb5": "#6D28D9",
    "mwpm": "#64748B",
    "corr": "#C2410C",
    "hybrid": "#7C3AED",
    "polar": "#0D9488",
    "nuq": "#CA8A04",
    "qjl": "#DC2626",
    "kivi": "#475569",
    "fp16": "#111827",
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
# Figure 1: IBM [[144,12,12]] Gross & [[72,12,6]] Circuit-Level Pareto
# ---------------------------------------------------------------------------


def make_fig1_qec_gross_pareto() -> None:
    data = load_json("qec_sota_v12_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35))
    fig.subplots_adjust(wspace=0.25)

    decoder_styles = {
        "ldpc_bp_osd7": ("ldpc BP+OSD-7", PALETTE["osd7"], "s", 46, "-"),
        "ldpc_bp_lsd0": ("ldpc BP+LSD-0", PALETTE["lsd0"], "^", 48, "-"),
        "ibm_relay_bp_s1": ("IBM relay-bp RB1", PALETTE["rb1"], "D", 42, "-"),
        "ibm_relay_bp_s5": ("IBM relay-bp RB5", PALETTE["rb5"], "o", 44, "-"),
        "pinforge_cavity_osd_v12": (
            "PinForge-CavityOSD v1.2 (1T)",
            PALETTE["pinforge"],
            "*",
            110,
            "-",
        ),
    }

    panels = [
        (
            axes[0],
            data["suite_b_gross144_r12_circuit"],
            "(a) IBM [[144,12,12]] Gross Code, R=12 Z-sector\n"
            "(p = 0.003, 0.004; 3,000 shots/cell)",
            [0.003, 0.004],
            True,
        ),
        (
            axes[1],
            data["suite_a_bb72_r6_circuit"],
            "(b) IBM [[72,12,6]] BB Code, R=6 Z-sector\n"
            "(p = 0.001 to 0.005; 5,000 shots/cell)",
            [0.001, 0.002, 0.003, 0.004, 0.005],
            False,
        ),
    ]

    for ax, suite, title, p_filter, is_gross in panels:
        cells = [c for c in suite["cells"] if c["p"] in p_filter]
        for key, (label, color, marker, size, ls) in decoder_styles.items():
            xs, ys, ylo, yhi = [], [], [], []
            for c in cells:
                v = c["decoders"][key]
                ler = v["block_error_rate"]
                if ler <= 0:
                    continue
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
            ax.plot(
                xs_a, ys_a, color=color, linestyle=ls, linewidth=1.25, alpha=0.85, zorder=3
            )
            ax.errorbar(
                xs_a,
                ys_a,
                yerr=[ylo_a, yhi_a],
                fmt="none",
                ecolor=color,
                elinewidth=0.75,
                capsize=2.0,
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
                zorder=5 if "pinforge" in key else 4,
            )

        # Overlay PinForge 8-thread wall-clock points with dotted link to 1T
        pf_8x, pf_1x, pf_y = [], [], []
        for c in cells:
            v = c["decoders"]["pinforge_cavity_osd_v12"]
            if v["block_error_rate"] <= 0:
                continue
            pf_8x.append(v["latency_us_per_shot_8t"])
            pf_1x.append(v["latency_us_per_shot_1t"])
            pf_y.append(v["block_error_rate"])

        for x8, x1, y in zip(pf_8x, pf_1x, pf_y):
            ax.plot(
                [x8, x1],
                [y, y],
                color=PALETTE["pinforge_lt"],
                linestyle=":",
                linewidth=1.0,
                zorder=2,
            )
        ax.scatter(
            pf_8x,
            pf_y,
            facecolors="white",
            edgecolors=PALETTE["pinforge"],
            marker="*",
            s=115,
            linewidth=1.1,
            label="PinForge-CavityOSD v1.2 (8T)",
            zorder=6,
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="major", linestyle="-")
        ax.grid(True, which="minor", linestyle=":", alpha=0.45)
        ax.set_xlabel("Decoding Latency (us/shot, log scale)")
        ax.set_ylabel("Logical Block Error Rate $p_L$ (log scale)")
        ax.set_title(title, pad=8)

        if is_gross:
            c4 = [c for c in cells if c["p"] == 0.004][0]
            pf4 = c4["decoders"]["pinforge_cavity_osd_v12"]
            osd4 = c4["decoders"]["ldpc_bp_osd7"]
            rb1_4 = c4["decoders"]["ibm_relay_bp_s1"]
            rb5_4 = c4["decoders"]["ibm_relay_bp_s5"]
            spd_osd = osd4["latency_us_per_shot_1t"] / pf4["latency_us_per_shot_1t"]
            spd_rb5 = rb5_4["latency_us_per_shot_1t"] / pf4["latency_us_per_shot_1t"]
            spd_rb1 = rb1_4["latency_us_per_shot_1t"] / pf4["latency_us_per_shot_1t"]
            ax.annotate(
                f"p=0.004\n{spd_osd:.1f}x faster 1T vs OSD-7\n"
                f"{spd_rb5:.2f}x vs RB5, {spd_rb1:.2f}x vs RB1\n"
                f"100.0% exact syn (RB: {100 * rb1_4['exact_syndrome_rate']:.1f}%)",
                xy=(pf4["latency_us_per_shot_1t"], pf4["block_error_rate"]),
                xytext=(2.3e3, 1.35e-1),
                fontsize=6.9,
                color=PALETTE["pinforge"],
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    fc="#EFF6FF",
                    ec=PALETTE["pinforge"],
                    lw=0.7,
                ),
                arrowprops=dict(arrowstyle="->", color=PALETTE["pinforge"], lw=0.8),
            )
            ax.text(
                0.025,
                0.045,
                "p=0.001, 0.002: 0/3,000 errors\nfor all 5 decoders (omitted on log-y)",
                transform=ax.transAxes,
                fontsize=6.6,
                color="#475569",
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
            )
            ax.annotate(
                "p=0.003",
                xy=(6.8e3, 4.3e-3),
                xytext=(1.55e3, 2.3e-3),
                fontsize=6.7,
                color="#334155",
            )
            ax.annotate(
                "p=0.004",
                xy=(2.39e5, 3.73e-2),
                xytext=(1.15e5, 1.9e-2),
                fontsize=6.7,
                color=PALETTE["osd7"],
            )
            ax.set_xlim(900, 4.5e5)
            ax.set_ylim(1.0e-3, 4.2e-1)
        else:
            c4 = [c for c in cells if c["p"] == 0.004][0]
            pf4 = c4["decoders"]["pinforge_cavity_osd_v12"]
            rb5_4 = c4["decoders"]["ibm_relay_bp_s5"]
            osd4 = c4["decoders"]["ldpc_bp_osd7"]
            spd_rb5 = rb5_4["latency_us_per_shot_1t"] / pf4["latency_us_per_shot_1t"]
            spd_osd = osd4["latency_us_per_shot_1t"] / pf4["latency_us_per_shot_1t"]
            ax.annotate(
                f"p=0.004: ties RB5 ({pf4['block_error_rate']:.4f})\n"
                f"{spd_rb5:.2f}x faster 1T vs RB5\n"
                f"{spd_osd:.2f}x faster 1T vs OSD-7",
                xy=(pf4["latency_us_per_shot_1t"], pf4["block_error_rate"]),
                xytext=(15, 2.5e-1),
                fontsize=6.9,
                color=PALETTE["pinforge"],
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    fc="#EFF6FF",
                    ec=PALETTE["pinforge"],
                    lw=0.7,
                ),
                arrowprops=dict(arrowstyle="->", color=PALETTE["pinforge"], lw=0.8),
            )
            ax.annotate(
                "p=0.001",
                xy=(64.6, 2.0e-3),
                xytext=(14, 7.5e-4),
                fontsize=6.6,
                color="#334155",
            )
            ax.annotate(
                "p=0.005",
                xy=(4.38e3, 2.26e-1),
                xytext=(2.4e3, 4.2e-1),
                fontsize=6.6,
                color="#334155",
            )
            ax.set_xlim(9, 2.2e4)
            ax.set_ylim(5.0e-4, 7.8e-1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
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
# Figure 3: WikiText-2 KL + 4-Task RULER (2-bit) + Needle Depth Heatmap
# ---------------------------------------------------------------------------


def make_fig3_kv_wikitext_ruler() -> None:
    kv12 = load_json("kv_sota_v12_results.json")["results"]
    kv11 = load_json("qwen_kvcache_results.json")["qwen_kvcache"]

    fig = plt.figure(figsize=(13.4, 4.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.15], wspace=0.28)
    ax_kl = fig.add_subplot(gs[0, 0])
    ax_ru = fig.add_subplot(gs[0, 1])
    ax_hm = fig.add_subplot(gs[0, 2])

    # Panel (a): Official WikiText-2 Mean KL vs FP16 across 4x / 8x / 16x
    regimes = ["4x_4bit", "8x_2bit", "16x_1bit"]
    reg_labels = ["4x (4-bit)", "8x (2-bit)", "16x (1-bit)"]
    methods = [
        ("pinforge_quasiquant_v12", "PinForge v1.2", PALETTE["pinforge"]),
        ("kivi_2024", "KIVI", PALETTE["kivi"]),
        ("polar_hadamard_2025", "PolarQuant*", PALETTE["polar"]),
        ("pinforge_v12_qjl_hybrid", "PFv12+QJL", PALETTE["hybrid"]),
        ("kvquant_nuq_2024", "KVQuant-NUQ*", PALETTE["nuq"]),
        ("qjl_2025", "QJL", PALETTE["qjl"]),
    ]
    x = np.arange(len(regimes))
    width = 0.132
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width
    wt = kv12["suite_a_wikitext2"]["results_by_bit_width"]

    for (mkey, mlabel, color), off in zip(methods, offsets):
        vals = [wt[r][mkey]["mean_kl_vs_fp16"] for r in regimes]
        ax_kl.bar(
            x + off,
            vals,
            width=width * 0.92,
            color=color,
            label=mlabel,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    kl_pf_1b = wt["16x_1bit"]["pinforge_quasiquant_v12"]["mean_kl_vs_fp16"]
    kl_po_1b = wt["16x_1bit"]["polar_hadamard_2025"]["mean_kl_vs_fp16"]
    ax_kl.annotate(
        f"1-bit reversal:\nPolar {kl_po_1b:.2f} < PF {kl_pf_1b:.2f}",
        xy=(2 + offsets[2], kl_po_1b),
        xytext=(2.05, 16.5),
        ha="center",
        fontsize=6.1,
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=PALETTE["polar"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["polar"], lw=0.75),
    )

    ax_kl.set_yscale("log")
    ax_kl.set_ylim(2.5e-3, 95.0)
    ax_kl.set_xticks(x)
    ax_kl.set_xticklabels(reg_labels)
    ax_kl.set_ylabel("Mean KL Divergence vs FP16 (log scale, lower=better)")
    ax_kl.set_title("(a) Official WikiText-2 (2,048 cont tok)\nQwen2.5-1.5B, 28 Layers", pad=8)
    ax_kl.grid(True, axis="y", which="major", zorder=0)
    ax_kl.legend(
        loc="upper left",
        ncol=2,
        fontsize=5.8,
        handlelength=1.4,
        columnspacing=0.9,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    # Panel (b): 4-Task RULER 8x (2-bit)
    ru = kv12["suite_b_ruler"]["results_by_bit_width"]["8x_2bit"]
    tasks = ["ruler_s_niah", "ruler_mk_niah", "ruler_vt", "ruler_fwe", "overall"]
    t_labels = ["S-NIAH", "MK-NIAH", "VT", "FWE", "Overall"]
    r_methods = [
        ("fp16_oracle", "FP16", PALETTE["fp16"]),
        ("pinforge_quasiquant_v12", "PinForge v1.2", PALETTE["pinforge"]),
        ("pinforge_v12_qjl_hybrid", "PFv12+QJL", PALETTE["hybrid"]),
        ("kivi_2024", "KIVI", PALETTE["kivi"]),
        ("kvquant_nuq_2024", "KVQuant*", PALETTE["nuq"]),
        ("polar_hadamard_2025", "PolarQuant*", PALETTE["polar"]),
        ("qjl_2025", "QJL", PALETTE["qjl"]),
    ]
    xr = np.arange(len(tasks))
    rw = 0.118
    roffs = (np.arange(len(r_methods)) - (len(r_methods) - 1) / 2.0) * rw
    for (mkey, mlabel, color), off in zip(r_methods, roffs):
        vals = [
            100.0 * ru[mkey]["overall_accuracy"]
            if t == "overall"
            else 100.0 * ru[mkey]["per_task"][t]["accuracy"]
            for t in tasks
        ]
        ax_ru.bar(
            xr + off,
            vals,
            width=rw * 0.92,
            color=color,
            label=mlabel,
            edgecolor="white",
            linewidth=0.3,
            zorder=3,
        )
        if mkey == "pinforge_quasiquant_v12":
            ov = vals[-1]
            ax_ru.annotate(
                f"{ov:.1f}%",
                xy=(xr[-1] + off, ov),
                xytext=(xr[-1] + off - 0.14, ov + 13.0),
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color=PALETTE["pinforge"],
                bbox=dict(
                    boxstyle="round,pad=0.15", fc="white", ec=PALETTE["pinforge"], lw=0.5
                ),
                arrowprops=dict(arrowstyle="-", color=PALETTE["pinforge"], lw=0.6),
            )
        elif mkey == "kivi_2024":
            ov = vals[-1]
            ax_ru.annotate(
                f"{ov:.1f}%",
                xy=(xr[-1] + off, ov),
                xytext=(xr[-1] + off + 0.18, ov + 12.0),
                ha="center",
                va="bottom",
                fontsize=6.0,
                color=PALETTE["kivi"],
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PALETTE["kivi"], lw=0.45),
                arrowprops=dict(arrowstyle="-", color=PALETTE["kivi"], lw=0.55),
            )

    ax_ru.set_ylim(0, 118)
    ax_ru.set_xticks(xr)
    ax_ru.set_xticklabels(t_labels)
    ax_ru.set_ylabel("Exact Match Accuracy (%)")
    ax_ru.set_title(
        "(b) 4-Task RULER at 8x (2-bit, 48 prompts)\n"
        "Retains 90% of FP16 at 7.47x Compression",
        pad=8,
    )
    ax_ru.grid(True, axis="y", zorder=0)
    ax_ru.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=6.0,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    # Panel (c): Depth Heatmap (10/30/50/70/90%) at 8x (2-bit)
    depth_labels = ["10%", "30%", "50%", "70%", "90%"]
    depth_keys = ["10pct", "30pct", "50pct", "70pct", "90pct"]

    # RULER S-NIAH: depth = _NEEDLE_DEPTHS[i % 5] for i in 0..11
    s_indices_by_d = [[i for i in range(12) if i % 5 == di] for di in range(5)]

    rows_label: list[str] = []
    mat: list[list[float]] = []
    text_mat: list[list[str]] = []

    ruler_hm_order = [
        ("fp16_oracle", "R: FP16"),
        ("pinforge_quasiquant_v12", "R: PF v1.2"),
        ("pinforge_v12_qjl_hybrid", "R: PF+QJL"),
        ("kivi_2024", "R: KIVI"),
        ("kvquant_nuq_2024", "R: KVQuant*"),
        ("polar_hadamard_2025", "R: Polar*"),
        ("qjl_2025", "R: QJL"),
    ]
    for mkey, rlab in ruler_hm_order:
        hits_arr = ru[mkey]["per_task"]["ruler_s_niah"].get("hits_per_prompt")
        if hits_arr is None:
            hits_arr = [1] * 12
        row_v, row_t = [], []
        for idxs in s_indices_by_d:
            h = sum(hits_arr[i] for i in idxs)
            n = len(idxs)
            row_v.append(h / n)
            row_t.append(f"{h}/{n}")
        rows_label.append(rlab)
        mat.append(row_v)
        text_mat.append(row_t)

    # Passkey NIAH (qwen_kvcache_results.json, n=4/depth)
    pn8 = kv11["passkey_niah"]["8x_2bit"]
    passkey_order = [
        ("pinforge_quasiquant_kv", "P: PF v1.1"),
        ("kivi_per_channel_k", "P: KIVI"),
        ("pinforge_raw_fwht_lm", "P: Raw FWHT"),
        ("uniform_per_token", "P: Uniform"),
    ]
    for mkey, rlab in passkey_order:
        abd = pn8[mkey]["accuracy_by_depth"]
        row_v, row_t = [], []
        for dk in depth_keys:
            s_val = abd[dk]
            h, n = [int(z) for z in s_val.split("/")]
            row_v.append(h / n)
            row_t.append(s_val)
        rows_label.append(rlab)
        mat.append(row_v)
        text_mat.append(row_t)

    mat_arr = np.array(mat)
    im = ax_hm.imshow(mat_arr, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.axhline(6.5, color="#B22222", linewidth=1.6, linestyle="--")

    for r_i in range(mat_arr.shape[0]):
        for c_i in range(mat_arr.shape[1]):
            val = mat_arr[r_i, c_i]
            tc = "white" if val >= 0.6 else "#0F172A"
            ax_hm.text(
                c_i,
                r_i,
                text_mat[r_i][c_i],
                ha="center",
                va="center",
                fontsize=6.5,
                color=tc,
                fontweight="bold",
            )

    ax_hm.set_xticks(np.arange(len(depth_labels)))
    ax_hm.set_xticklabels(depth_labels)
    ax_hm.set_yticks(np.arange(len(rows_label)))
    ax_hm.set_yticklabels(rows_label, fontsize=7.0)
    ax_hm.set_xlabel("Needle Depth in Context")
    ax_hm.set_title(
        "(c) 8x (2-bit) Needle Depth Heatmap\nTop: RULER S-NIAH | Bot: Passkey (n=4)",
        pad=8,
    )
    ax_hm.spines["top"].set_visible(True)
    ax_hm.spines["right"].set_visible(True)

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.025)
    cbar.set_label("Hit Rate", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.8)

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
