#!/usr/bin/env python3
"""Generate Figure 3 of the PinForge QEC paper from sealed Receipt #10.

Reads every count, rate, confidence interval, latency, and fitted power-law
slope directly from ../benchmarks/qec_v14_prestige_results.json (Ed25519 +
RFC 6962 Merkle sealed). Zero hardcoded experimental numbers. Writes the
vector PDF ./figures/fig_qec_v14_loglog_scaling.pdf and, optionally, a PNG
preview to a caller-supplied path (``--preview PATH``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPERS_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPERS_DIR.parent
RECEIPT = REPO_ROOT / "benchmarks" / "qec_v14_prestige_results.json"
OUT_PDF = PAPERS_DIR / "figures" / "fig_qec_v14_loglog_scaling.pdf"

# Same colorblind-safe palette as generate_figures.py (Figures 1 and 2).
COLORS = {
    "pinforge_v13_hq": "#0F4C81",
    "pinforge_v13_fast": "#0284C7",
    "ldpc_bp_osd7": "#B22222",
    "ldpc_bp_lsd0": "#D97706",
    "ibm_relay_bp_s1": "#0E7C66",
    "ibm_relay_bp_s5": "#6D28D9",
}
# Panel (b) count-label offsets in points, per decoder, per p cell.
LABEL_OFFSETS = {
    "ldpc_bp_lsd0": [(5, 4), (-14, 7)],
    "ibm_relay_bp_s1": [(-34, -3), (6, 2)],
    "pinforge_v13_fast": [(-30, 6), (6, 3)],
    "pinforge_v13_hq": [(5, -10), (6, -10)],
}
# key -> (label, marker, marker size in points^2, log-x jitter factor)
STYLES = {
    "ldpc_bp_osd7": ("ldpc BP+OSD-7", "s", 34, 0.955),
    "ldpc_bp_lsd0": ("ldpc BP+LSD-0", "^", 38, 0.970),
    "ibm_relay_bp_s1": ("IBM relay-bp RB1", "D", 30, 0.985),
    "ibm_relay_bp_s5": ("IBM relay-bp RB5", "o", 34, 1.000),
    "pinforge_v13_fast": ("PFv13-Fast", "P", 58, 1.020),
    "pinforge_v13_hq": ("PFv13-HQ", "*", 100, 1.040),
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
            "legend.fontsize": 7.0,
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


def load_receipt() -> dict[str, Any]:
    with RECEIPT.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def cp_yerr(dec: dict[str, Any]) -> tuple[float, float]:
    """Asymmetric Clopper-Pearson error bar lengths (floored for log axes)."""
    ler = dec["block_error_rate"]
    lo, hi = dec["clopper_pearson_95_ci"]
    return max(1e-7, ler - lo), max(1e-7, hi - ler)


def panel_a(ax: plt.Axes, s1: dict[str, Any]) -> None:
    cells = sorted(s1["cells"], key=lambda c: c["p"])
    fits = s1["loglog_power_law_fits_sub_threshold"]
    sub_ps = [c["p"] for c in cells if c["regime"] == "sub_threshold"]
    knee_ps = [c["p"] for c in cells if c["regime"] != "sub_threshold"]

    if knee_ps:
        ax.axvspan(
            0.5 * (max(sub_ps) + min(knee_ps)),
            min(knee_ps) * 1.12,
            color="#F1F5F9",
            zorder=0,
            lw=0,
        )
        knee_cell = [c for c in cells if c["p"] == min(knee_ps)][0]
        ax.text(
            min(knee_ps) * 1.005,
            1.2e-4,
            f"above knee\n{knee_cell['shots']:,} shots\n(not in fit)",
            fontsize=6.0,
            ha="center",
            color="#475569",
        )

    p_grid = np.logspace(np.log10(min(sub_ps) * 0.93), np.log10(max(sub_ps) * 1.04), 50)
    p_ext = np.logspace(np.log10(max(sub_ps) * 1.04), np.log10(max(knee_ps or sub_ps) * 1.03), 20)
    for key, (label, marker, size, jit) in STYLES.items():
        color = COLORS[key]
        xs = np.array([c["p"] * jit for c in cells])
        decs = [c["decoders"][key] for c in cells]
        ys = np.array([d["block_error_rate"] for d in decs])
        errs = np.array([cp_yerr(d) for d in decs]).T
        ax.errorbar(
            xs, ys, yerr=errs, fmt="none", ecolor=color, elinewidth=0.8, capsize=2.0, alpha=0.7, zorder=3
        )
        is_pf = key.startswith("pinforge")
        ax.scatter(
            xs,
            ys,
            color=color,
            marker=marker,
            s=size,
            edgecolor="white",
            linewidth=0.45,
            zorder=6 if is_pf else 4,
        )
        fit = fits[key]
        a, b = fit["intercept_a"], fit["slope_beta"]
        ax.plot(
            p_grid,
            10.0 ** (a + b * np.log10(p_grid)),
            color=color,
            lw=1.45 if is_pf else 0.95,
            ls="-" if is_pf else "--",
            alpha=0.9,
            zorder=2,
        )
        ax.plot(p_ext, 10.0 ** (a + b * np.log10(p_ext)), color=color, lw=0.7, ls=":", alpha=0.6, zorder=1)
        ax.plot(
            [],
            [],
            color=color,
            marker=marker,
            ls="-" if is_pf else "--",
            lw=1.2,
            ms=7.5 if key == "pinforge_v13_hq" else 5.0,
            mec="white",
            mew=0.4,
            label=(
                f"{label}: $\\beta$={b:.2f}$\\pm${fit['slope_beta_se_propagated']:.2f} "
                f"($R^2$={fit['r_squared']:.4f})"
            ),
        )

    # Annotate the p=0.004 HQ point with paired McNemar results vs the best baselines.
    c4 = [c for c in cells if abs(c["p"] - 0.004) < 1e-12][0]
    hq4 = c4["decoders"]["pinforge_v13_hq"]
    mc = c4["pairwise_mcnemar_hq"]
    ax.annotate(
        f"p=0.004, n={c4['shots']:,}: PFv13-HQ\n{hq4['errors']} err "
        f"(pL={hq4['block_error_rate']:.4f})\n"
        f"-{mc['vs_ldpc_bp_osd7']['rel_ler_reduction_pct']:.1f}% vs OSD-7 "
        f"(p={mc['vs_ldpc_bp_osd7']['mcnemar']['p_value']:.1e})\n"
        f"-{mc['vs_ibm_relay_bp_s5']['rel_ler_reduction_pct']:.1f}% vs RB5 "
        f"(p={mc['vs_ibm_relay_bp_s5']['mcnemar']['p_value']:.1e})",
        xy=(c4["p"] * STYLES["pinforge_v13_hq"][3], hq4["block_error_rate"]),
        xytext=(0.00292, 4.0e-5),
        fontsize=6.0,
        color=COLORS["pinforge_v13_hq"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=COLORS["pinforge_v13_hq"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["pinforge_v13_hq"], lw=0.75),
        zorder=8,
    )
    c2 = [c for c in cells if abs(c["p"] - 0.002) < 1e-12][0]
    pmin = min(
        v["mcnemar"]["p_value"]
        for k, v in c2["pairwise_mcnemar_hq"].items()
        if k != "vs_pinforge_v13_fast"
    )
    errs2 = [f"{STYLES[k][0].split()[-1]} {c2['decoders'][k]['errors']}" for k in STYLES]
    ax.text(
        0.00222,
        2.3e-6,
        f"p=0.002 floor (n={c2['shots']:,}), errors:\n{', '.join(errs2[:3])},\n{', '.join(errs2[3:])};\n"
        f"all HQ McNemar p >= {pmin:.3f} (n.s.)",
        fontsize=5.7,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6),
        zorder=8,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.00182, max(knee_ps or sub_ps) * 1.12)
    ax.set_ylim(1.5e-6, 1.0)
    ticks = [c["p"] for c in cells]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.3f}" for t in ticks])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.grid(True, which="major", linestyle="-")
    ax.grid(True, which="minor", linestyle=":", alpha=0.45)
    ax.set_xlabel("Physical Circuit Error Rate $p$ (log scale)")
    ax.set_ylabel("Logical Block Error Rate $p_L$ (log scale)")
    ax.set_title(
        "(a) Gross [[144,12,12]] R=12 Z-Sector Log-Log Scaling\n"
        f"({s1['sub_threshold_total_shots']:,} sub-threshold + "
        f"{s1['total_shots'] - s1['sub_threshold_total_shots']:,} knee shots, "
        "Clopper-Pearson 95% CIs, WLS fit)",
        pad=8,
    )
    ax.legend(
        loc="upper left",
        fontsize=5.9,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        handlelength=2.0,
        borderpad=0.4,
        labelspacing=0.32,
    )


def panel_b(ax: plt.Axes, s2: dict[str, Any]) -> None:
    cells = sorted(s2["cells"], key=lambda c: c["p"])
    keys = ["ldpc_bp_lsd0", "ibm_relay_bp_s1", "pinforge_v13_fast", "pinforge_v13_hq"]
    p_marker_fill = {0: "full", 1: "none"}

    for key in keys:
        label, marker, size, _ = STYLES[key]
        color = COLORS[key]
        xs = [c["decoders"][key]["latency_us_per_shot_1t"] / 1000.0 for c in cells]
        ys = [c["decoders"][key]["block_error_rate"] for c in cells]
        errs = np.array([cp_yerr(c["decoders"][key]) for c in cells]).T
        ax.plot(xs, ys, color=color, lw=1.0, alpha=0.75, zorder=2)
        ax.errorbar(
            xs, ys, yerr=errs, fmt="none", ecolor=color, elinewidth=0.8, capsize=2.2, alpha=0.7, zorder=3
        )
        for i, (x, y, c) in enumerate(zip(xs, ys, cells)):
            ax.scatter(
                [x],
                [y],
                marker=marker,
                s=size * 1.15,
                color=color if p_marker_fill[i] == "full" else "white",
                edgecolor=color if p_marker_fill[i] != "full" else "white",
                linewidth=1.1 if p_marker_fill[i] != "full" else 0.45,
                zorder=6,
            )
            d = c["decoders"][key]
            ax.annotate(
                f"{d['errors']}/{d['shots']:,}",
                xy=(x, y),
                xytext=LABEL_OFFSETS[key][i],
                textcoords="offset points",
                fontsize=5.8,
                color=color,
                fontweight="bold" if key.startswith("pinforge") else "normal",
                zorder=7,
            )
        ax.plot([], [], color=color, marker=marker, lw=1.0, ms=6.5 if "hq" in key else 4.8, label=label)

    # 8-thread wall-clock markers for both PinForge presets.
    for key in ["pinforge_v13_fast", "pinforge_v13_hq"]:
        _, marker, size, _ = STYLES[key]
        color = COLORS[key]
        for c in cells:
            d = c["decoders"][key]
            x1 = d["latency_us_per_shot_1t"] / 1e3
            x8 = d["latency_us_per_shot_8t"] / 1e3
            y = d["block_error_rate"]
            ax.plot([x8, x1], [y, y], color=color, ls=":", lw=0.9, alpha=0.8, zorder=2)
            ax.scatter([x8], [y], marker="|", s=110, color=color, linewidth=1.5, zorder=6)
    ax.plot([], [], color="#334155", marker="|", ls=":", lw=0.9, ms=8, mew=1.5, label="PFv13 8T wall clock")

    # Global BP+OSD-7: 5-shot solo latency probe only (error rate not estimable).
    for i, c in enumerate(cells):
        pr = c["decoders"]["ldpc_bp_osd7_probe"]
        xo = pr["latency_us_per_shot_1t"] / 1000.0
        ax.axvline(xo, color=COLORS["ldpc_bp_osd7"], ls="--" if i == 0 else "-.", lw=0.9, alpha=0.8, zorder=1)
        ax.text(
            xo * 0.93,
            4.0e-4 if i == 0 else 1.2e-4,
            f"OSD-7 probe p={c['p']:.3f}\n{pr['errors']}/{pr['shots']} err, {xo / 1000.0:.1f} s/shot",
            rotation=0,
            ha="right",
            va="center",
            fontsize=5.6,
            color=COLORS["ldpc_bp_osd7"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
            zorder=7,
        )
    ax.plot([], [], color=COLORS["ldpc_bp_osd7"], ls="--", lw=0.9, label="BP+OSD-7 5-shot 1T probe")
    ax.scatter([], [], marker="o", s=26, color="#334155", label=f"filled: p={cells[0]['p']:.3f}")
    ax.scatter(
        [],
        [],
        marker="o",
        s=26,
        facecolor="white",
        edgecolor="#334155",
        label=f"hollow: p={cells[1]['p']:.3f}",
    )

    c4 = cells[-1]
    mh = c4["pairwise_mcnemar_hq"]["vs_ibm_relay_bp_s1"]
    mf = c4["pairwise_mcnemar_fast"]["vs_ibm_relay_bp_s1"]
    ax.text(
        0.025,
        0.035,
        f"p={c4['p']:.3f}: HQ vs RB1 -{mh['rel_ler_reduction_pct']:.1f}% "
        f"(n10={mh['mcnemar']['n10_fixed']}, n01={mh['mcnemar']['n01_broken']}, "
        f"p={mh['mcnemar']['p_value']:.1e})\n"
        f"Fast vs RB1 -{mf['rel_ler_reduction_pct']:.1f}% (p={mf['mcnemar']['p_value']:.1e}); "
        f"PFv13 exact syn {100 * c4['decoders']['pinforge_v13_hq']['exact_syndrome_rate']:.1f}% "
        f"vs RB1 {100 * c4['decoders']['ibm_relay_bp_s1']['exact_syndrome_rate']:.1f}%",
        transform=ax.transAxes,
        fontsize=5.9,
        color=COLORS["pinforge_v13_hq"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=COLORS["pinforge_v13_hq"], lw=0.7),
        zorder=8,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(12.0, 6.0e4)
    ax.set_ylim(1.5e-5, 1.0)
    ax.grid(True, which="major", linestyle="-")
    ax.grid(True, which="minor", linestyle=":", alpha=0.45)
    ax.set_xlabel("Decoding Latency (ms/shot, log scale; markers = solo 1T)")
    ax.set_ylabel("Logical Block Error Rate $p_L$ (log scale)")
    c0 = cells[0]
    ax.set_title(
        "(b) Full Coupled X+Z Gross Code, R=12\n"
        f"({c0['n_det']:,} x {c0['n_err']:,} DEM, {c0['nnz']:,} nnz, "
        f"{c0['shots']:,} shots/cell, Clopper-Pearson 95% CIs)",
        pad=8,
    )
    ax.legend(
        loc="upper left",
        fontsize=5.9,
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.32,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, default=None, help="optional PNG preview path")
    args = parser.parse_args()

    setup_rcparams()
    rec = load_receipt()
    s1 = rec["suite_1_gross144_r12_z_loglog"]
    s2 = rec["suite_2_gross144_r12_joint_xz_nonzero"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.0]})
    fig.subplots_adjust(wspace=0.22)
    panel_a(axes[0], s1)
    panel_b(axes[1], s2)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.06)
    print(f"wrote {OUT_PDF.name} ({OUT_PDF.stat().st_size:,} B), merkle_root={rec['merkle_root'][:16]}...")
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=220, bbox_inches="tight", pad_inches=0.06)
        print(f"wrote preview {args.preview}")
    plt.close(fig)


if __name__ == "__main__":
    main()
