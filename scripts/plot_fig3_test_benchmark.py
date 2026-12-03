#!/usr/bin/env python3
"""Figure 3 (Computers & Geosciences native style — revised per reviewer items):
Held-out test benchmark across 114 Cook Inlet recordings (72 earthquakes, 53,585 weak P refs).
(a) Local -> Interval trajectories for all eight model configurations with an inset of the top-right cluster,
    highlighting PhaseNet-DAS scratch (44.25% -> 34.25%, -76.4% within-fit avg unmatched drop) and
    Aligned E2 (43.60% -> 42.21%, -33.2%).
(b) Per-earthquake weak P timing gain across all 14 events + dedicated bottom Pooled row distinguishing the
    paired 95% earthquake-bootstrap CI ([+0.65, +3.32] pp, capped error bar) from the leave-one-out
    sensitivity range ([+1.40, +2.26] pp, neutral grey band).
"""
import csv
import json
from collections import defaultdict
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation" / "data"
OUT = ROOT / "build" / "figures"

C_INK  = "#1A1A1A"
C_GREY = "#595959"
C_BLUE = "#1F5A92"
C_RED  = "#B2182B"
C_GRID = "#E2E2E2"
C_TOL  = "#EBEBEB"


def set_journal_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "axes.edgecolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def box_ax(ax, lw=0.65):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_color(C_INK)
    ax.tick_params(top=True, right=True, direction="in")


def main():
    set_journal_style()

    metrics = {}
    with (EVAL / "shared_readout_metrics.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            metrics[(r["model"], r["readout"])] = {
                "weak_P_R10": float(r["weak_P_R10"]),
                "labelled_F1": float(r["labelled_F1"]),
            }

    summary = json.loads((EVAL / "shared_readout_summary.json").read_text())
    # Exact within-fit averaged relative unmatched reductions (paper convention!)
    within_fit_red = {}
    for m, d in summary["models"].items():
        reds = [100.0 * (fit[0][8] - fit[1][8]) / fit[0][8] for fit in d["totals_by_fit"]]
        within_fit_red[m] = float(np.mean(reds))

    pooled_ci = summary["full_minus_comparator_under_interval"]["adapted"]["weak_P_R10"]  # [est, lo, hi]

    eq_tot = defaultdict(lambda: [0, 0, 0])
    with (EVAL / "shared_readout_counts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["readout"] != "interval":
                continue
            if r["model"] == "adapted":
                eq_tot[r["source"]][0] += int(r["weak_P_hit10"])
                eq_tot[r["source"]][2] += int(r["weak_P_n"])
            elif r["model"] == "aligned":
                eq_tot[r["source"]][1] += int(r["weak_P_hit10"])

    eq_rows = []
    tot_b = tot_a = tot_n = 0
    for sid, (hb, ha, n) in eq_tot.items():
        if n > 0:
            eq_rows.append((100.0 * (ha - hb) / n, ha - hb, n, sid))
            tot_b += hb; tot_a += ha; tot_n += n
    eq_rows.sort(key=lambda x: x[0], reverse=True)
    overall = 100.0 * (tot_a - tot_b) / tot_n
    loo = [100.0 * ((tot_a - tot_b) - r[1]) / (tot_n - r[2]) for r in eq_rows]

    fig = plt.figure(figsize=(6.55, 3.60), dpi=300)
    ax_a = fig.add_axes([0.082, 0.145, 0.460, 0.77])
    ax_b = fig.add_axes([0.652, 0.145, 0.333, 0.77])

    # =========================================================================
    # (a) Local -> Interval Trajectories + Zoomed Top-Right Inset
    # =========================================================================
    ax_a.grid(True, color=C_GRID, lw=0.45, ls="--", zorder=0)

    enc_specs = [
        ("deepsub_scratch",  "DeepSubDAS (scratch)",    C_GREY, -0.4, -1.7, "center"),
        ("deepsub_imagenet", "DeepSubDAS (ImageNet)",   C_GREY,  1.4, -0.2, "left"),
        ("pretrained",       "PhaseNet-DAS (released)", C_GREY,  1.2,  0.6, "left"),
        ("scratch",          "PhaseNet-DAS (scratch)",  C_RED,   0.0, -2.1, "center"),
        ("adapted",          "",                        C_INK,   0.0,  0.0, "right"),
        ("standard_tf",      "",                        C_INK,   0.0,  0.0, "right"),
        ("same_time",        "",                        C_GREY,  0.0,  0.0, "right"),
        ("aligned",          "",                        C_BLUE,  0.0,  0.0, "right"),
    ]

    for key, lbl, col, dx, dy, ha in enc_specs:
        x0 = metrics[(key, "local")]["labelled_F1"]
        y0 = metrics[(key, "local")]["weak_P_R10"]
        x1 = metrics[(key, "interval")]["labelled_F1"]
        y1 = metrics[(key, "interval")]["weak_P_R10"]
        red = within_fit_red[key]
        is_ours = (key == "aligned")
        is_scr = (key == "scratch")

        if np.hypot(x1 - x0, y1 - y0) > 0.5:
            ax_a.add_patch(FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>",
                mutation_scale=6.5 if is_ours else 5.2,
                lw=1.3 if is_ours else (1.1 if is_scr else 0.8),
                color=col, shrinkA=3.0, shrinkB=4.0, zorder=4 if is_ours else 3
            ))

        ax_a.scatter([x0], [y0], s=20 if not is_ours else 24, marker="o",
                     fc="white", ec=col, lw=0.9 if not is_ours else 1.15, zorder=5)
        ax_a.scatter([x1], [y1], s=36 if is_ours else 24, marker="D",
                     fc=col, ec="white", lw=0.5 if is_ours else 0.4,
                     zorder=7 if is_ours else 5)

        if lbl:
            txt = lbl
            if is_scr:
                txt = lbl + "\n" + r"44.25% $\rightarrow$ 34.25%" + f"\n(−{red:.1f}% unmatched)"
            ax_a.annotate(
                txt, xy=(x1, y1), xytext=(x1 + dx, y1 + dy),
                fontsize=6.3, color=col, ha=ha, va="center", zorder=8, linespacing=1.12
            )

    # Dashed zoom box around the adapted top-right frontier (padded clear of markers)
    zx0, zx1, zy0, zy1 = 89.8, 93.9, 39.2, 44.6
    ax_a.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                             fc="none", ec=C_GREY, lw=0.6, ls=":", zorder=6))

    # Clean zoomed inset positioned with wide white clearance from the red scratch arrow
    ax_in = fig.add_axes([0.098, 0.438, 0.184, 0.292])
    ax_in.set_facecolor("white")
    ax_in.grid(True, color=C_GRID, lw=0.4, ls="--", zorder=0)

    # Plot all four adapted-family trajectories (adapted and standard_tf are virtually coincident:
    # 92.152 vs 92.156 F1 and 40.310 vs 40.317 weak P recall, so they share one clear annotation).
    inset_draw = [
        ("adapted",     C_INK),
        ("standard_tf", C_INK),
        ("same_time",   C_GREY),
        ("aligned",     C_BLUE),
    ]
    for key, col in inset_draw:
        x0 = metrics[(key, "local")]["labelled_F1"]
        y0 = metrics[(key, "local")]["weak_P_R10"]
        x1 = metrics[(key, "interval")]["labelled_F1"]
        y1 = metrics[(key, "interval")]["weak_P_R10"]
        is_ours = (key == "aligned")
        ax_in.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>",
            mutation_scale=5.8 if is_ours else 4.8,
            lw=1.25 if is_ours else 0.75,
            color=col, shrinkA=3.0, shrinkB=4.0, zorder=4 if is_ours else 3
        ))
        ax_in.scatter([x0], [y0], s=20, marker="o", fc="white", ec=col, lw=0.95, zorder=5)
        ax_in.scatter([x1], [y1], s=32 if is_ours else 22, marker="D", fc=col, ec="white", lw=0.45, zorder=6)

    # Non-overlapping labels in open whitespace of the inset
    x_al, y_al = metrics[("aligned", "interval")]["labelled_F1"], metrics[("aligned", "interval")]["weak_P_R10"]
    ax_in.annotate(
        "Aligned E2\n" + r"(43.6 $\rightarrow$ 42.2%)",
        xy=(x_al, y_al), xytext=(92.88, 44.42),
        fontsize=5.5, fontweight="bold", color=C_BLUE,
        ha="center", va="center", linespacing=1.08, zorder=8
    )

    x_st, y_st = metrics[("same_time", "interval")]["labelled_F1"], metrics[("same_time", "interval")]["weak_P_R10"]
    ax_in.annotate(
        "Same-time",
        xy=(x_st, y_st), xytext=(92.72, 41.15),
        fontsize=5.5, color=C_GREY, ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.45, shrinkA=1, shrinkB=3.5),
        zorder=8
    )

    x_ad, y_ad = metrics[("adapted", "interval")]["labelled_F1"], metrics[("adapted", "interval")]["weak_P_R10"]
    ax_in.annotate(
        "Adapted & Transformer\n(coincident)",
        xy=(x_ad, y_ad), xytext=(92.15, 39.42),
        fontsize=5.3, color=C_INK, ha="center", va="center", linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=C_INK, lw=0.45, shrinkA=1, shrinkB=3.8),
        zorder=8
    )

    ax_in.set_xlim(90.35, 93.95)
    ax_in.set_ylim(38.75, 45.35)
    ax_in.set_xticks([90.5, 91.5, 92.5, 93.5])
    ax_in.set_yticks([40, 42, 44])
    ax_in.tick_params(labelsize=5.5, length=2.2, pad=1.5)
    ax_in.set_title("Top-right zoom", fontsize=6.0, loc="left", pad=2, color=C_GREY)
    box_ax(ax_in, lw=0.55)

    # Legend tucked cleanly at upper left above the inset
    ax_a.scatter([], [], s=20, marker="o", fc="white", ec=C_INK, lw=0.95, label="Local maxima")
    ax_a.scatter([], [], s=24, marker="D", fc=C_INK, ec="white", lw=0.45, label="Interval peak")
    leg = ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=True, fancybox=False,
                      facecolor="white", edgecolor=C_INK, fontsize=6.3, handletextpad=0.3, borderpad=0.28, ncol=2)
    leg.get_frame().set_linewidth(0.45)

    ax_a.set_xlim(50, 96.5)
    ax_a.set_ylim(22.0, 47.5)
    ax_a.set_xticks([55, 65, 75, 85, 95])
    ax_a.set_yticks([25, 30, 35, 40, 45])
    ax_a.set_xlabel("Labelled-channel F1 at ±0.5 s (%)")
    ax_a.set_ylabel("Weak P recall at ±0.1 s (%)")
    ax_a.set_title("(a) Effect of the peak rule (8 model configurations)", loc="left", fontweight="normal", pad=5)
    box_ax(ax_a)

    # =========================================================================
    # (b) Per-earthquake weak P gain + right-aligned value column (zero line overlap!)
    # =========================================================================
    ye = np.arange(len(eq_rows))
    deltas = np.array([r[0] for r in eq_rows])
    eq_ids = [r[3] for r in eq_rows]

    ax_b.grid(axis="x", color=C_GRID, lw=0.45, ls="--", zorder=0)
    # Subtle vertical grey band = Leave-one-earthquake-out sensitivity range
    ax_b.axvspan(min(loo), max(loo), color=C_TOL, zorder=1)
    ax_b.axvline(overall, color=C_BLUE, lw=0.85, ls="--", zorder=1.5)
    ax_b.axvline(0.0, color=C_INK, lw=0.70, zorder=2)
    # Light hairline separating plotting region from dedicated right-aligned value column
    ax_b.axvline(6.35, color="#E0E0E0", lw=0.60, zorder=1)

    for yi, d in zip(ye, deltas):
        col = C_BLUE if d >= 0 else C_RED
        ax_b.plot([0, d], [yi, yi], color=col, lw=1.10, zorder=3)
        ax_b.scatter([d], [yi], s=20, marker="o", fc=col, ec="white", lw=0.4, zorder=4)
        txt = f"{d:+.1f}".replace("-", "−")
        ax_b.text(7.95, yi, txt, va="center", ha="right", fontsize=6.2, color=col, zorder=6)

    # Divider line & dedicated Pooled row at y = 14.9 with capped paired 95% bootstrap CI
    y_pool = 14.9
    ax_b.axhline(13.95, color="#BDBDBD", lw=0.6, ls=":", zorder=2)
    ax_b.errorbar(
        [pooled_ci[0]], [y_pool],
        xerr=[[pooled_ci[0] - pooled_ci[1]], [pooled_ci[2] - pooled_ci[0]]],
        fmt="D", ms=4.8, color=C_BLUE, mfc=C_BLUE, mec="white", mew=0.5,
        elinewidth=1.15, capsize=2.6, capthick=0.95, zorder=6
    )
    ax_b.text(7.95, y_pool, f"+{pooled_ci[0]:.2f}", va="center", ha="right",
              fontsize=6.3, fontweight="bold", color=C_BLUE, zorder=6)

    # Summary key tucked cleanly in wide-open upper-left quadrant (x in [-4, 0], rows 0-11)
    ax_b.text(-3.70, 0.15, "12 / 14 improved\nGrey band: LOO\nBar: 95% CI",
              fontsize=5.9, color=C_INK, ha="left", va="top", linespacing=1.24,
              bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="#D0D0D0", lw=0.45), zorder=7)

    ax_b.set_yticks(list(ye) + [y_pool])
    ax_b.set_yticklabels(eq_ids + ["Pooled"], fontsize=6.3)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.invert_yaxis()
    ax_b.set_ylim(15.75, -0.75)
    ax_b.set_xlim(-4.0, 8.25)
    ax_b.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_b.set_xlabel(r"$\Delta$ Weak P recall at $\pm 0.1$ s (pp)")
    ax_b.set_title("(b) Per-earthquake gain (14 weak-P events)", loc="left", fontweight="normal", pad=5)
    box_ax(ax_b)
    ax_b.tick_params(axis="y", left=True, right=False, length=2.4)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig3.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig3.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig3.pdf and Fig3.png in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 3.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    OUT = parser.parse_args().out_dir
    main()
