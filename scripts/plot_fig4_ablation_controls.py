#!/usr/bin/env python3
"""Figure 4 (Computers & Geosciences native style — revised per reviewer items):
(a) 2x2 validation factorial ablation (Weak P+S recall vs unmatched reports) connecting EACH of the 3 paired
    fits with thin lines alongside large 3-fit mean symbols and clear direction of decreasing unmatched counts.
(b) Equal-capacity controls cleanly split into TWO visibly labelled sub-facets:
      Top:    Test weak P / interval peaks (14 eq)
      Bottom: Validation weak P+S / local maxima (23 eq)
(c) Cumulative unmatched-report reduction share across 44 validation earthquakes (Rank 1: 14,610/29,047 = 50.3%;
    remaining 43 summed per fit then averaged: 21.65%).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation" / "data"
OUT = ROOT / "build" / "figures"

C_INK  = "#1A1A1A"
C_GREY = "#595959"
C_BLUE = "#1F5A92"
C_RED  = "#B2182B"
C_GRID = "#E2E2E2"
C_TOL  = "#F2F2F2"


def set_journal_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 7.9,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.65,
        "axes.edgecolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def box_ax(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color(C_INK)
    ax.tick_params(top=True, right=True, direction="in")


def main():
    set_journal_style()

    archive = json.loads((EVAL / "factorial_development.json").read_text())
    rates = np.asarray(archive["scope"]["all"]["rates"], dtype=float)  # (3 seeds, 4 arms, 9 metrics)
    rec_fits = 100.0 * rates[:, :, 0]        # weak_R10 (%)
    unm_fits = rates[:, :, 4] / 1000.0       # known_unmatched (x10^3)
    rec_m = rec_fits.mean(axis=0)
    unm_m = unm_fits.mean(axis=0)

    dev_means = {}
    with (EVAL / "development_means.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["scope"] == "ALL":
                dev_means[r["model"]] = float(r["weak_R10"])
    samp_ci = json.loads((EVAL / "sampling_intervals.json").read_text())
    test_sum = json.loads((EVAL / "shared_readout_summary.json").read_text())["full_minus_comparator_under_interval"]

    al_unm = defaultdict(int)
    ep_unm = defaultdict(int)
    with (EVAL / "development_record_counts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "ALIGNED":
                al_unm[r["source"]] += int(r["known_unmatched"])
            elif r["method"] == "EPISODE_APEX":
                ep_unm[r["source"]] += int(r["known_unmatched"])
    red_eq = {s: al_unm[s] - ep_unm[s] for s in al_unm}
    counts = np.asarray([c for _, c in sorted(red_eq.items(), key=lambda v: (-v[1], v[0]))], dtype=float)
    ranks = np.arange(1, len(counts) + 1)
    cum = 100.0 * np.cumsum(counts) / counts.sum()

    fig = plt.figure(figsize=(6.55, 2.95), dpi=300)
    ax_a  = fig.add_axes([0.078, 0.175, 0.240, 0.715])
    # Split (b) into two crisp stacked facets with shared x-axis!
    ax_b1 = fig.add_axes([0.468, 0.595, 0.238, 0.295])
    ax_b2 = fig.add_axes([0.468, 0.175, 0.238, 0.365], sharex=ax_b1)
    ax_c  = fig.add_axes([0.788, 0.175, 0.197, 0.715])

    # =========================================================================
    # (a) 2x2 Validation Factorial Ablation (connecting each paired fit with thin lines!)
    # =========================================================================
    ax_a.grid(True, color=C_GRID, lw=0.45, ls="--", zorder=0)
    arm_meta = [
        (0, C_INK,  "o", "white"),
        (1, C_BLUE, "o", "white"),
        (2, C_INK,  "D", C_INK),
        (3, C_BLUE, "D", C_BLUE),
    ]
    # Connect each paired fit (0->1->3 and 0->2->3) with thin light-grey lines
    for s in range(rec_fits.shape[0]):
        ax_a.plot([unm_fits[s, 0], unm_fits[s, 1], unm_fits[s, 3]],
                  [rec_fits[s, 0], rec_fits[s, 1], rec_fits[s, 3]],
                  color="#B8C4D0", lw=0.60, ls="-", alpha=0.65, zorder=1.5)
        ax_a.plot([unm_fits[s, 0], unm_fits[s, 2], unm_fits[s, 3]],
                  [rec_fits[s, 0], rec_fits[s, 2], rec_fits[s, 3]],
                  color="#CCCCCC", lw=0.55, ls=":", alpha=0.65, zorder=1.5)

    for idx, col_a, mk, mfc in arm_meta:
        ax_a.scatter(unm_fits[:, idx], rec_fits[:, idx], s=11, marker=mk,
                     fc="white" if mfc == "white" else col_a, ec=col_a,
                     lw=0.55, alpha=0.42, zorder=2.5)

    for s_i, e_i in [(0, 1), (2, 3)]:
        ax_a.add_patch(FancyArrowPatch((unm_m[s_i], rec_m[s_i]), (unm_m[e_i], rec_m[e_i]),
                                       arrowstyle="-|>", mutation_scale=6.5, lw=1.1, color=C_BLUE,
                                       shrinkA=4.5, shrinkB=5.0, zorder=4))
    for s_i, e_i in [(0, 2), (1, 3)]:
        ax_a.add_patch(FancyArrowPatch((unm_m[s_i], rec_m[s_i]), (unm_m[e_i], rec_m[e_i]),
                                       arrowstyle="-|>", mutation_scale=6.5, lw=1.0, color=C_RED,
                                       ls="--", shrinkA=4.5, shrinkB=5.0, zorder=4))

    for idx, col_a, mk, mfc in arm_meta:
        is_final = (idx == 3)
        ax_a.scatter([unm_m[idx]], [rec_m[idx]], s=42 if is_final else 30, marker=mk,
                     fc=mfc, ec=col_a if mfc == "white" else "white",
                     lw=1.15 if mfc == "white" else 0.5, zorder=6)

    ax_a.text(28.5, 50.85, "−30.8% unmatched\n(interval peaks)", fontsize=5.9,
              color=C_RED, ha="center", va="bottom", linespacing=1.1)
    ax_a.text(26.4, 48.95, "+1.39 pp\n(aligned)", fontsize=5.9,
              color=C_BLUE, ha="center", va="center", linespacing=1.1,
              bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=7)
    ax_a.annotate("Both On", xy=(unm_m[3], rec_m[3] + 0.14), xytext=(18.5, 50.75),
                  fontsize=6.2, fontweight="bold", color=C_BLUE, ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.55))
    ax_a.text(32.8, 47.42, "Both Off", fontsize=6.0, color=C_GREY, ha="center")
    ax_a.text(36.9, 45.95, "Faint: 3 paired fits; bold: means", fontsize=5.5,
              color=C_GREY, ha="left", va="bottom", style="italic",
              bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.95), zorder=7)

    ax_a.set_xlim(15.0, 37.8)
    ax_a.set_ylim(45.7, 52.1)
    ax_a.set_xticks([18, 24, 30, 36])
    ax_a.set_yticks([46, 48, 50])
    ax_a.invert_xaxis()
    ax_a.set_xlabel(r"Unmatched reports ($\times 10^3$, fewer $\rightarrow$)")
    ax_a.set_ylabel(r"Weak P+S recall, $\pm 0.1$ s (%)")
    ax_a.set_title("(a) 2×2 validation ablation", loc="left", fontweight="normal", pad=5)
    box_ax(ax_a)

    # =========================================================================
    # (b) Faceted Equal-Capacity Controls: Test weak P vs Validation weak P+S
    # =========================================================================
    rows_test = [
        ("vs. Adapted",    test_sum["adapted"]["weak_P_R10"][0],   test_sum["adapted"]["weak_P_R10"][1],   test_sum["adapted"]["weak_P_R10"][2]),
        ("vs. Same-time",  test_sum["same_time"]["weak_P_R10"][0], test_sum["same_time"]["weak_P_R10"][1], test_sum["same_time"]["weak_P_R10"][2]),
    ]
    rows_val = [
        ("vs. Adapted",    100*(dev_means["ALIGNED"] - dev_means["CNN"]),
                           100*archive["contrasts"]["ALIGNED vs CNN"]["weak_R10"]["ci95"][0],
                           100*archive["contrasts"]["ALIGNED vs CNN"]["weak_R10"]["ci95"][1]),
        ("vs. Same-time",  100*(dev_means["ALIGNED"] - dev_means["SAME_TIME"]),
                           100*samp_ci["aligned_minus_same_time"][0],
                           100*samp_ci["aligned_minus_same_time"][1]),
        ("vs. 2D offsets", 100*(dev_means["ALIGNED"] - dev_means["LOCAL_DEFORMABLE_2D"]),
                           100*samp_ci["aligned_minus_two_dimensional"][0],
                           100*samp_ci["aligned_minus_two_dimensional"][1]),
    ]

    # Top facet (b1): Test Weak P / Interval peaks (14 eq)
    ax_b1.axvline(0.0, color=C_INK, lw=0.72, ls="--", zorder=1)
    ax_b1.grid(axis="x", color=C_GRID, lw=0.45, ls="--", zorder=0)
    for yi, (lbl, est, lo, hi) in enumerate(rows_test):
        ax_b1.errorbar([est], [yi], xerr=[[est - lo], [hi - est]],
                       fmt="D", ms=4.5, color=C_BLUE, mfc=C_BLUE, mec=C_BLUE,
                       elinewidth=1.05, capsize=2.3, capthick=0.85, zorder=4)
        ax_b1.text(est, yi - 0.25, f"{est:+.2f}", ha="center", va="bottom",
                   fontsize=6.2, fontweight="bold", color=C_BLUE)
    ax_b1.set_yticks([0, 1])
    ax_b1.set_yticklabels([r[0] for r in rows_test], fontsize=6.4)
    ax_b1.invert_yaxis()
    ax_b1.set_ylim(1.55, -0.78)
    ax_b1.set_xlim(-0.65, 3.65)
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    ax_b1.text(0.98, 0.08, "Test weak P / interval (14 eq)", transform=ax_b1.transAxes,
               fontsize=5.8, color=C_BLUE, ha="right", va="bottom", style="italic")
    ax_b1.set_title("(b) Paired gains over controls", loc="left", fontweight="normal", pad=5)
    box_ax(ax_b1)
    ax_b1.tick_params(axis="y", left=True, right=False)

    # Bottom facet (b2): Validation Weak P+S / Local maxima (23 eq)
    ax_b2.axvline(0.0, color=C_INK, lw=0.72, ls="--", zorder=1)
    ax_b2.grid(axis="x", color=C_GRID, lw=0.45, ls="--", zorder=0)
    for yi, (lbl, est, lo, hi) in enumerate(rows_val):
        ax_b2.errorbar([est], [yi], xerr=[[est - lo], [hi - est]],
                       fmt="o", ms=4.1, color=C_INK, mfc="white", mec=C_INK, mew=0.9,
                       elinewidth=0.85, capsize=2.3, capthick=0.85, zorder=4)
        x_txt = est + (0.09 if yi == 2 else 0.0)
        ax_b2.text(x_txt, yi - 0.25, f"{est:+.2f}", ha="center", va="bottom",
                   fontsize=6.1, color=C_INK,
                   bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.96), zorder=6)
    ax_b2.set_yticks([0, 1, 2])
    ax_b2.set_yticklabels([r[0] for r in rows_val], fontsize=6.4)
    ax_b2.invert_yaxis()
    ax_b2.set_ylim(2.55, -0.75)
    ax_b2.set_xticks([0, 1, 2, 3])
    ax_b2.text(0.98, 0.07, "Val. weak P+S / local (23 eq)", transform=ax_b2.transAxes,
               fontsize=5.8, color=C_GREY, ha="right", va="bottom", style="italic")
    ax_b2.set_xlabel(r"$\Delta$ Weak recall, $\pm 0.1$ s (pp, 95% CI)")
    box_ax(ax_b2)
    ax_b2.tick_params(axis="y", left=True, right=False)

    # =========================================================================
    # (c) Event-level cumulative reduction share (44 validation earthquakes)
    # =========================================================================
    ax_c.grid(axis="y", color=C_GRID, lw=0.45, ls="--", zorder=0)
    ax_c.axvspan(29.5, 45.0, color=C_TOL, zorder=0.5)
    ax_c.axvline(29.5, color=C_GREY, lw=0.65, ls=":", zorder=2)

    rx = np.r_[0, ranks]
    ry = np.r_[0, cum]
    ax_c.plot(rx, ry, color=C_BLUE, lw=1.35, zorder=3)
    ax_c.scatter([1], [cum[0]], s=26, marker="D", fc=C_RED, ec="white", lw=0.45, zorder=5)

    ax_c.annotate(f"Rank 1:\n{cum[0]:.1f}%\n(14,610/29,047)", xy=(1.4, cum[0]), xytext=(9.2, 29.0),
                  fontsize=5.8, color=C_RED, linespacing=1.1,
                  arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.65, shrinkA=0, shrinkB=2))
    ax_c.text(37.2, 50.0, "15 events\nunchanged", fontsize=5.9, color=C_GREY, ha="center", va="center")
    ax_c.text(15.2, 4.5, "29 / 44 reduced\nOther 43: −21.65%", fontsize=5.8, color=C_INK, ha="center", va="bottom")

    ax_c.set_xlim(0, 45.2)
    ax_c.set_ylim(0, 108)
    ax_c.set_xticks([1, 15, 29, 44])
    ax_c.set_yticks([0, 50, 100])
    ax_c.set_xlabel("Validation earthquake rank")
    ax_c.set_ylabel("Cumulative share (%)")
    ax_c.set_title("(c) Event reduction share", loc="left", fontweight="normal", pad=5)
    box_ax(ax_c)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig4.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig4.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig4.pdf and Fig4.png in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 4.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    OUT = parser.parse_args().out_dir
    main()
