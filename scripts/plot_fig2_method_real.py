#!/usr/bin/env python3
"""Figure 2 (Computers & Geosciences native style — flagship methodological overview):
(a) Complete PhaseNet-DAS encoder-decoder (E1-E5, D4-D1 with upsampled/concatenated widths),
    centre-anchored E2' sampling (+9,961 params; 10,681,027 -> 10,690,988), explicit 'Concat'
    junction at D2 (avoiding element-wise sum ambiguity), and interval peak selection.
(b) Unfolded interior of E2 -> E2' using measured Head-1 feature traces and attention weights
    (five_column_example.npz & feature_readout.npz, rec. 11707188): 5 native channels
    (3677, 3741, 3805 fixed at 8.80 s, 3869, 3933) read at learned times (9.68, 9.90, 8.80,
    9.33, 8.72 s), weighted by measured attention weights (0.348, 0.265, 0.049, 0.214, 0.124)
    back into the anchored centre (0.195 -> 0.244; net update +0.131), then branching to E3
    and D2 (Concat).
(c) Measured 100 Hz S-wave probability curve on channel 3 (separate fit, rec. 11707188)
    showing trough 0.555 > 0.30 merging two local maxima (21.86, 21.99 s) into one pick.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "data"
OUT = ROOT / "build" / "figures"

C_INK    = "#1A1A1A"
C_GREY   = "#595959"
C_LGREY  = "#A0A0A0"
C_BLUE   = "#1F5A92"
C_BLUEBG = "#EEF4FA"
C_RED    = "#B2182B"
C_TOL    = "#EDEDED"


def set_journal_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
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


def tbox(ax, x, y, w, h, text, fc="white", ec=C_INK, lw=0.7, fs=6.8,
         bold=False, color=C_INK, linespacing=1.12, zorder=4):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=zorder))
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=color, ha="center", va="center",
            linespacing=linespacing, zorder=zorder + 1)


def arrow(ax, p0, p1, color=C_INK, lw=0.75, ls="-", ms=5.5, rad=0.0, zorder=5):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms,
        lw=lw, ls=ls, color=color, shrinkA=0, shrinkB=0,
        connectionstyle=conn, zorder=zorder
    ))


def draw_panel_a(ax):
    """(a) Complete PhaseNet-DAS architecture with explicit D2 'Concat' label and callout into (b)."""
    ax.set_xlim(0, 18.7)
    ax.set_ylim(0.15, 4.78)
    ax.axis("off")

    ax.text(0.0, 4.62, "(a) PhaseNet-DAS architecture and the two additions (shaded)",
            fontsize=8.3, color=C_INK, ha="left", va="center")

    # Real miniature DAS wavefield thumbnail
    z = np.load(DATA / "test_weakP_11731031.npz", allow_pickle=True)
    w = z["wave_zoom"][80:330, ::4].astype(float)
    w -= np.median(w, axis=0, keepdims=True)
    sos = butter(4, (3.0, 12.0), btype="bandpass", fs=100.0, output="sos")
    w = sosfiltfilt(sos, w, axis=0)
    vm = np.quantile(np.abs(w), 0.96)
    ax.imshow(w, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm,
              extent=[0.12, 1.62, 1.24, 2.98], interpolation="bilinear", rasterized=True, zorder=2)
    ax.add_patch(Rectangle((0.12, 1.24), 1.50, 1.74, fc="none", ec=C_INK, lw=0.65, zorder=3))
    ax.text(0.87, 1.07, "DAS gather\n" + r"($T \times C$, 100 Hz)",
            fontsize=6.3, color=C_INK, ha="center", va="top", linespacing=1.10)

    cy = 2.11
    specs = [
        ("E1",  2.05, 0.72, 1.98, "E1\n16",      "white",  C_INK,  0.65, False, C_INK),
        ("E2",  3.08, 0.72, 1.64, "E2\n32",      "white",  C_INK,  0.65, False, C_INK),
        ("E2′", 4.16, 1.46, 1.64, "E2′\nSampling\n(+9,961)", C_BLUEBG, C_BLUE, 1.05, True, C_BLUE),
        ("E3",  6.02, 0.72, 1.26, "E3\n64",      "white",  C_INK,  0.65, False, C_INK),
        ("E4",  7.04, 0.72, 0.94, "E4\n128",     "white",  C_INK,  0.65, False, C_INK),
        ("E5",  8.06, 0.76, 0.68, "E5\n256",     "white",  C_INK,  0.65, False, C_INK),
        ("D4",  9.12, 0.92, 0.94, "D4\n128/256", "white",  C_INK,  0.65, False, C_INK),
        ("D3", 10.34, 0.92, 1.26, "D3\n64/128",  "white",  C_INK,  0.65, False, C_INK),
        ("D2", 11.68, 0.92, 1.64, "D2\n32/64",   "white",  C_INK,  0.65, False, C_INK),
        ("D1", 12.90, 0.86, 1.98, "D1\n16/32",   "white",  C_INK,  0.65, False, C_INK),
    ]

    centers = {}
    for name, x, w_, h_, lbl, fc, ec, lw, bold, col in specs:
        y = cy - h_ / 2
        tbox(ax, x, y, w_, h_, lbl, fc=fc, ec=ec, lw=lw, fs=6.4, bold=bold, color=col)
        centers[name] = (x, y, w_, h_)

    # Main horizontal arrows
    arrow(ax, (1.64, cy), (2.03, cy), color=C_INK, lw=0.72)
    seq = [s[0] for s in specs]
    for a_k, b_k in zip(seq[:-1], seq[1:]):
        xa, ya, wa, ha = centers[a_k]
        xb, yb, wb, hb = centers[b_k]
        is_b = (a_k == "E2′" or b_k == "E2′")
        arrow(ax, (xa + wa + 0.02, cy), (xb - 0.03, cy),
              color=C_BLUE if is_b else C_INK, lw=1.0 if is_b else 0.72)

    # Explicit 'Concat' box at the D2 skip entry (replaces ⊕ to prevent element-wise sum ambiguity)
    xd2, yd2, wd2, hd2 = centers["D2"]
    cx_cat = xd2 + wd2 / 2
    cw_cat, ch_cat = 0.94, 0.30
    cy_cat = yd2 + hd2 + 0.34
    tbox(ax, cx_cat - cw_cat / 2, cy_cat - ch_cat / 2, cw_cat, ch_cat, "Concat",
         fc=C_BLUEBG, ec=C_BLUE, lw=0.85, fs=6.0, bold=True, color=C_BLUE, zorder=6)
    arrow(ax, (cx_cat, cy_cat - ch_cat / 2 - 0.01), (cx_cat, yd2 + hd2 + 0.02),
          color=C_BLUE, lw=0.95, ms=4.8)

    # Overhead skip rails
    skips = [
        ("E1", "D1", 4.14, C_GREY, 0.58, "--"),
        ("E3", "D3", 3.24, C_GREY, 0.58, "--"),
        ("E4", "D4", 2.92, C_GREY, 0.58, "--"),
    ]
    for src, dst, y_rail, col, lw, ls in skips:
        xs, ys, ws, hs = centers[src]
        xd, yd, wd, hd = centers[dst]
        x1, y1 = xs + ws / 2, ys + hs
        x2, y2 = xd + wd / 2, yd + hd
        ax.plot([x1, x1, x2], [y1, y_rail, y_rail], color=col, lw=lw, ls=ls, zorder=3)
        arrow(ax, (x2, y_rail), (x2, y2 + 0.03), color=col, lw=lw, ls=ls, ms=4.5)

    # Dedicated highlighted E2' -> D2 (Concat) skip path
    xe, ye, we, he = centers["E2′"]
    x_e2, y_e2 = xe + we / 2, ye + he
    y_e2_rail = 3.70
    ax.plot([x_e2, x_e2, cx_cat], [y_e2, y_e2_rail, y_e2_rail], color=C_BLUE, lw=1.05, zorder=4)
    arrow(ax, (cx_cat, y_e2_rail), (cx_cat, cy_cat + ch_cat / 2 + 0.02),
          color=C_BLUE, lw=1.05, ms=5.0)

    ax.text(7.90, 4.20, "Encoder–decoder skips (4× steps, decoder widths before/after concatenation)",
            fontsize=6.3, color=C_GREY, ha="center", va="bottom", style="italic")
    ax.text(8.60, 3.76, "Updated E2′ feeds E3 and the D2 skip connection",
            fontsize=6.5, color=C_BLUE, ha="center", va="bottom")

    # Output probabilities & Interval peak selection
    px = 14.18
    tbox(ax, px, 1.31, 1.34, 1.60, "P, S, BG\nscores\n(100 Hz)", fc="white", ec=C_INK, lw=0.65, fs=6.5)
    arrow(ax, (centers["D1"][0] + centers["D1"][2] + 0.02, cy), (px - 0.03, cy), color=C_INK, lw=0.72)

    ix = 15.96
    tbox(ax, ix, 1.31, 2.52, 1.60, "Interval peak\nselection\n" + r"$p > 0.30$," + "\n" + r"gap $\leq 0.10$ s",
         fc=C_BLUEBG, ec=C_BLUE, lw=1.05, fs=6.4, bold=True, color=C_BLUE, linespacing=1.14)
    arrow(ax, (px + 1.34 + 0.02, cy), (ix - 0.03, cy), color=C_BLUE, lw=1.05)

    # Bottom backbone bracket
    ax.plot([2.05, 13.76], [0.85, 0.85], color=C_GREY, lw=0.6)
    ax.plot([2.05, 2.05], [0.85, 0.93], color=C_GREY, lw=0.6)
    ax.plot([13.76, 13.76], [0.85, 0.93], color=C_GREY, lw=0.6)
    ax.text(8.90, 0.74, "Backbone frozen during sampling-layer training",
            fontsize=6.4, color=C_GREY, ha="center", va="top")

    # Subtle downward callout arrow linking E2' Sampling to Panel (b) directly below
    ax.plot([x_e2, x_e2], [ye - 0.02, 0.22], color=C_BLUE, lw=0.80, ls=":", zorder=2)
    ax.text(x_e2 + 0.14, 0.36, "Unfolded in (b)", fontsize=6.0, color=C_BLUE, style="italic",
            ha="left", va="center", bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.9))


def draw_panel_b(fig):
    """(b) Unfolded 5 measured Head-1 feature traces + attention-weighted merge back into ch. 3805 -> E2'."""
    fc = np.load(DATA / "five_column_example.npz", allow_pickle=True)
    fr = np.load(DATA / "feature_readout.npz", allow_pickle=True)
    st = json.loads((DATA / "Fig2_sample_times.json").read_text())

    idx = int(np.where(fr["query_rows"] == 55)[0][0])  # query t = 8.80 s (row 55)
    t_q = float(st["query_time_s"])                    # 8.80 s
    ch_ids = st["channel"]                             # [3677, 3741, 3805, 3869, 3933]
    offsets_km = np.array(st["column_offset"], dtype=float) * (16.0 * 9.57 / 1000.0)

    steps = fc["steps"].astype(float)                  # -18..+18 E2 steps around row 55
    t_axis = t_q + steps * 0.16                        # seconds (5.92 .. 11.68 s)
    v_traces = fc["value_traces"].astype(float)        # (5, 37)

    t_learn = fr["learned_times"][:, idx].astype(float)
    v_learn = fr["learned_values"][:, idx].astype(float)
    w_learn = fr["learned_weights"][:, idx].astype(float)
    v_same  = fr["native_values"][:, idx].astype(float)
    ctx_same  = float(fr["native_context"][idx])       # 0.1953
    ctx_learn = float(fr["learned_context"][idx])      # 0.2436
    v_centre  = float(fc["centre_value"])              # 0.1125
    delta_v1  = ctx_learn - v_centre                   # +0.1311

    # Panel (b) header spanning cleanly over the 5 traces and merge column (clear of Panel c)
    fig.text(0.025, 0.562, "(b) Five-channel E2 sampling (head 1, first value component, recording 11707188)",
             fontsize=8.2, color=C_INK, ha="left", va="bottom")

    # Left: 5 stacked real Head-1 value trace axes (top = ch 3677, middle = ch 3805 fixed, bottom = ch 3933)
    x_tr, w_tr = 0.105, 0.275
    y_bot_all, y_top_all = 0.085, 0.530
    gap = 0.010
    row_h = (y_top_all - y_bot_all - 4 * gap) / 5.0
    row_centers_y = []

    t_lo, t_hi = 7.40, 10.32
    y_min, y_max = -0.16, 0.58

    for i in range(5):
        # Row 0 at top, row 4 at bottom
        y0 = y_top_all - (i + 1) * row_h - i * gap
        row_centers_y.append(y0 + row_h / 2.0)
        ax_r = fig.add_axes([x_tr, y0, w_tr, row_h])

        is_centre = (i == 2)
        # Shaded moveout bound [t_q - 1.12, t_q + 1.12]
        ax_r.axvspan(t_q - 1.12, t_q + 1.12, color=C_BLUEBG if is_centre else C_TOL,
                     alpha=0.85 if is_centre else 0.70, zorder=0)
        ax_r.axvline(t_q, color=C_INK, lw=0.65, ls="--", zorder=2)

        # Plot measured Head-1 value trace
        ax_r.plot(t_axis, v_traces[i], color=C_INK, lw=0.95, zorder=3)

        if is_centre:
            ax_r.scatter([t_q], [v_centre], s=26, marker="s", fc=C_INK, ec="white", lw=0.5, zorder=6)
            ax_r.text(t_q + 0.10, 0.42, "8.80 s (fixed)", fontsize=5.8, fontweight="bold",
                      color=C_INK, ha="left", va="center",
                      bbox=dict(boxstyle="square,pad=0.04", fc=C_BLUEBG, ec="none", alpha=0.9), zorder=7)
        else:
            # Simultaneous read at 8.80 s (open circle) & learned read at t_learn[i] (red diamond)
            ax_r.scatter([t_q], [v_same[i]], s=18, marker="o", fc="white", ec=C_INK, lw=0.80, zorder=5)
            ax_r.scatter([t_learn[i]], [v_learn[i]], s=28, marker="D", fc=C_RED, ec="white", lw=0.45, zorder=6)
            # Horizontal shift arrow from 8.80 s toward learned read time
            if abs(t_learn[i] - t_q) > 0.18:
                y_arr = min(max(v_learn[i], 0.08), 0.44)
                dx_pad = -0.10 if t_learn[i] > t_q else 0.10
                arrow(ax_r, (t_q, y_arr), (t_learn[i] + dx_pad, y_arr), color=C_RED, lw=0.75, ms=4.2, zorder=4)
            # Read time tag positioned clearly without colliding with trace/marker
            if i == 0:
                ax_r.text(t_learn[i] + 0.08, 0.44, f"{t_learn[i]:.2f} s", fontsize=5.7, color=C_RED,
                          ha="left", va="center", zorder=7)
            elif i == 1:
                ax_r.text(t_learn[i] - 0.05, 0.48, f"{t_learn[i]:.2f} s", fontsize=5.7, color=C_RED,
                          ha="right", va="center", zorder=7)
            elif i == 3:
                ax_r.text(t_learn[i] + 0.09, 0.40, f"{t_learn[i]:.2f} s", fontsize=5.7, color=C_RED,
                          ha="left", va="center", zorder=7)
            else:  # i == 4 (8.72 s)
                ax_r.text(t_learn[i] - 0.12, 0.36, f"{t_learn[i]:.2f} s", fontsize=5.7, color=C_RED,
                          ha="right", va="center", zorder=7)

        ax_r.set_xlim(t_lo, t_hi)
        ax_r.set_ylim(y_min, y_max)
        ax_r.set_yticks([0.0, 0.4])
        ax_r.tick_params(axis="y", labelsize=5.6, length=2.0, pad=1.5)
        ax_r.set_xticks([7.68, 8.80, 9.92])

        # Channel + offset label on the left margin
        off_str = "0 km\n(fixed)" if is_centre else f"{offsets_km[i]:+.2f} km"
        ax_r.set_ylabel(f"ch. {ch_ids[i]}\n{off_str}", fontsize=5.9,
                        fontweight="bold" if is_centre else "normal",
                        color=C_BLUE if is_centre else C_INK,
                        rotation=0, ha="right", va="center", labelpad=14)

        if i < 4:
            plt.setp(ax_r.get_xticklabels(), visible=False)
        else:
            ax_r.set_xticklabels(["7.68\n(−1.12)", "8.80\n(query)", "9.92\n(+1.12)"], fontsize=6.0)
            ax_r.set_xlabel("Feature time in recording (s)", fontsize=7.4, labelpad=2.5)

        if i == 0:
            ax_r.text(0.02, 1.07, "Head 1 values (grey band, ±1.12 s)",
                      transform=ax_r.transAxes, fontsize=5.8, color=C_GREY, ha="left", va="bottom", style="italic")

        box_ax(ax_r, lw=0.75 if is_centre else 0.55)
        if is_centre:
            for sp in ax_r.spines.values():
                sp.set_color(C_BLUE)

    # Middle: Measured attention-weighted merge canvas (aligned vertically to the 5 rows!)
    ax_m = fig.add_axes([x_tr + w_tr + 0.005, y_bot_all, 0.248, y_top_all - y_bot_all])
    ax_m.set_xlim(0.0, 1.0)
    ax_m.set_ylim(y_bot_all, y_top_all)
    ax_m.axis("off")

    # Anchor coordinates inside ax_m
    y_mid = row_centers_y[2]   # centre row (ch. 3805)
    # Single unified Weighted Merge + Centre Subtraction box (with crisp vertical gap above E2')
    bx0, bw0, bh0 = 0.41, 0.57, 0.152
    by0 = y_mid - bh0 / 2.0 + 0.024

    # Converging arrows from all 5 rows with measured weights a_{1,d}
    for i, yc in enumerate(row_centers_y):
        is_c = (i == 2)
        col = C_INK if is_c else C_RED
        lw_w = 0.65 + 2.4 * w_learn[i]   # line thickness reflects measured weight
        y_target = (by0 + bh0 / 2.0) + (2 - i) * 0.022
        ax_m.add_patch(FancyArrowPatch(
            (0.01, yc), (bx0 - 0.018, y_target),
            arrowstyle="-|>", mutation_scale=4.8,
            lw=lw_w, color=col, shrinkA=0, shrinkB=0,
            connectionstyle="arc3,rad=0.0", zorder=4
        ))
        x_lbl = 0.068 if i == 3 else 0.025
        y_lbl = yc + (0.017 if i in (0, 1, 2) else (-0.014 if i == 3 else -0.018))
        ax_m.text(x_lbl, y_lbl, f"{w_learn[i]:.3f}", fontsize=5.5,
                  fontweight="bold" if w_learn[i] > 0.25 else "normal",
                  color=col, ha="left", va="center",
                  bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.92), zorder=6)

    # Central Weighted Merge + Centre Update box (ch. 3805, 8.80 s)
    tbox(ax_m, bx0, by0, bw0, bh0,
         "Weighted merge at ch. 3805\n"
         + r"$\sum a_{1,d}\tilde{v}_{1,d} = \mathbf{0.244}$" + "\n"
         + r"(same-time: $0.195$)" + "\n"
         + r"Centre $=0.113$" + "\n"
         + r"$[\Delta v_1]_1 = \mathbf{+0.131}$",
         fc="white", ec=C_INK, lw=0.75, fs=5.4, color=C_INK, linespacing=1.18, zorder=5)

    # Compact legend cleanly tucked above the merge box (zero overlap with arrows/labels)
    leg_y = y_top_all - 0.010
    ax_m.add_patch(Rectangle((bx0, leg_y - 0.088), bw0, 0.088, fc="white", ec=C_LGREY, lw=0.45, zorder=4))
    leg_rows = [
        (leg_y - 0.018, "o", "white", C_INK, 0.80, "Same-time (8.80 s)"),
        (leg_y - 0.044, "D", C_RED,   "white", 0.45, "Learned Head-1 read"),
        (leg_y - 0.070, "s", C_INK,   "white", 0.45, "Fixed centre (3805)"),
    ]
    for yl, mk, fc_, ec_, lwm, txt in leg_rows:
        ax_m.scatter([bx0 + 0.06], [yl], s=18, marker=mk, fc=fc_, ec=ec_, lw=lwm, zorder=6)
        ax_m.text(bx0 + 0.12, yl, txt, fontsize=5.3, color=C_INK, ha="left", va="center", zorder=6)

    # Bottom E2' residual box & 2 outgoing branches (E3 and D2 Concat)
    e2_h = 0.078
    e2_y = y_bot_all + 0.052
    tbox(ax_m, bx0, e2_y, bw0, e2_h,
         "4 heads + residual\n"
         + r"$\mathrm{E2}' = \mathrm{E2} + \gamma W_O[\Delta v_{1..4}]$",
         fc=C_BLUEBG, ec=C_BLUE, lw=0.95, fs=5.5, bold=True, color=C_BLUE, linespacing=1.16, zorder=5)
    arrow(ax_m, (bx0 + bw0 / 2, by0 - 0.004), (bx0 + bw0 / 2, e2_y + e2_h + 0.004),
          color=C_BLUE, lw=1.0, ms=5.0)

    # Two outgoing sapphire arrows from E2' -> E3 and D2 (Concat)
    x_left_br = bx0 + 0.13
    x_right_br = bx0 + bw0 - 0.14
    arrow(ax_m, (x_left_br, e2_y - 0.003), (x_left_br, y_bot_all + 0.022),
          color=C_BLUE, lw=0.95, ms=4.6)
    arrow(ax_m, (x_right_br, e2_y - 0.003), (x_right_br, y_bot_all + 0.022),
          color=C_BLUE, lw=0.95, ms=4.6)
    ax_m.text(x_left_br, y_bot_all + 0.008, "to E3", fontsize=5.8, fontweight="bold",
              color=C_BLUE, ha="center", va="center")
    ax_m.text(x_right_br, y_bot_all + 0.008, "to D2\n(Concat)", fontsize=5.5, fontweight="bold",
              color=C_BLUE, ha="center", va="center", linespacing=1.02)

    # Header directly above the weight arrows (completely clear of row 1 arrow)
    fig.text(x_tr + w_tr + 0.008, y_top_all + 0.005, "Weights (sum = 1)",
             fontsize=5.6, color=C_GREY, ha="left", va="bottom", style="italic")


def draw_panel_c(ax):
    """(c) Real 100 Hz S-phase probability curve (ch. 3, separate fit on rec. 11707188)."""
    e = json.loads((DATA / "episode_example.json").read_text())
    p = np.asarray(e["values"], dtype=np.float32)
    samples = e["first_sample"] + np.arange(len(p))
    t = samples / float(e["frequency"])
    peaks = [int(s) for s in e["peaks"]]
    apex = int(e["apex"])
    idx_peaks = [int(s - samples[0]) for s in peaks]
    bounds = np.array(e["bounds"]) / float(e["frequency"])

    i_lo, i_hi = min(idx_peaks), max(idx_peaks)
    i_trough = i_lo + int(np.argmin(p[i_lo:i_hi + 1]))
    t_tr, p_tr = float(t[i_trough]), float(p[i_trough])

    ax.axvspan(bounds[0], bounds[1], color=C_TOL, zorder=0)
    ax.axhline(0.30, color=C_RED, lw=0.80, ls="--", zorder=2)
    ax.plot(t, p, color=C_INK, lw=1.25, zorder=3)

    for ip, pk in zip(idx_peaks, peaks):
        keep = (pk == apex)
        ax.scatter([t[ip]], [p[ip]], s=34 if keep else 26,
                   marker="D" if keep else "o",
                   fc=C_BLUE if keep else "white",
                   ec="white" if keep else C_INK,
                   lw=0.55 if keep else 0.95, zorder=5)
        ax.axvline(t[ip], color=C_BLUE if keep else C_GREY, lw=0.60, ls=":", ymax=p[ip] / 0.76, zorder=2)

    ax.annotate("Discarded\n(21.86 s)", xy=(t[idx_peaks[0]], p[idx_peaks[0]] + 0.012),
                xytext=(21.62, 0.64), fontsize=6.2, color=C_GREY, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=0.58, shrinkA=0, shrinkB=2))
    ax.annotate("Retained peak\n(21.99 s)", xy=(t[idx_peaks[1]], p[idx_peaks[1]] + 0.012),
                xytext=(22.28, 0.64), fontsize=6.3, color=C_BLUE, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.68, shrinkA=0, shrinkB=2))
    ax.annotate(f"Trough {p_tr:.3f} > 0.30", xy=(t_tr, p_tr - 0.012),
                xytext=(21.97, 0.398), fontsize=5.8, color=C_INK, ha="center", va="top",
                bbox=dict(boxstyle="square,pad=0.10", fc=C_TOL, ec="none", alpha=0.98),
                arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=0.55, shrinkA=0, shrinkB=2), zorder=7)

    ax.text(22.49, 0.318, r"$p = 0.30$", fontsize=6.2, color=C_RED, ha="right", va="bottom",
            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=6)
    ax.text((bounds[0] + bounds[1]) / 2, 0.035,
            "Active interval (21.60–22.32 s)\nLocal: 2 picks; interval: 1 pick",
            fontsize=6.0, color=C_INK, ha="center", va="bottom")

    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0.0, 0.76)
    ax.set_xticks([21.50, 21.75, 22.00, 22.25, 22.50])
    ax.set_yticks([0.0, 0.3, 0.6])
    ax.set_xlabel("Time in recording (s)", fontsize=7.4)
    ax.set_ylabel("S-wave probability", fontsize=7.4)
    ax.set_title("(c) Interval peak selection (ch. 3)", loc="left", fontweight="normal", pad=5)
    box_ax(ax)


def main():
    set_journal_style()
    fig = plt.figure(figsize=(6.65, 5.75), dpi=300)

    ax_a = fig.add_axes([0.015, 0.605, 0.97, 0.375])
    draw_panel_a(ax_a)

    draw_panel_b(fig)

    ax_c = fig.add_axes([0.705, 0.085, 0.275, 0.445])
    draw_panel_c(ax_c)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig2.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig2.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig2.pdf and Fig2.png in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 2.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    OUT = parser.parse_args().out_dir
    main()
