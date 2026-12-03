#!/usr/bin/env python3
"""Figure 1 (Computers & Geosciences native style — full 600-channel audit):
Measured weak-P case on KKFLS test earthquake 11731031 (ML 2.6, depth 121.1 km, 10 August 2023).
(a) Normalised DAS amplitude (3-12 Hz bandpass and 96th-pct clipping for display only) + released P reference.
(b) Adapted-backbone P probability map + all 600 archived interval peaks.
(c) Aligned-E2 P probability map + all 600 archived interval peaks.
(d) Full-range residual distribution across ALL 600 archived peaks showing BOTH -0.10 s and +0.10 s boundaries
    and preserving all negative residuals on the two stretches near 30 km.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from scipy.signal import butter, sosfiltfilt
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "data"
OUT = ROOT / "build" / "figures"

C_INK  = "#1A1A1A"
C_GREY = "#595959"
C_BLUE = "#1F5A92"
C_RED  = "#B2182B"
C_TOL  = "#EDEDED"


def set_journal_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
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


def box_ax(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color(C_INK)
    ax.tick_params(top=True, right=True, direction="in")


def main():
    set_journal_style()
    z = np.load(DATA / "test_weakP_11731031.npz", allow_pickle=True)

    fs = 100.0
    step = 9.57 / 1000.0  # km
    t0, t1, c0, c1 = 788, 1249, 3000, 3600

    # Display window 8.60-11.30 s around the weak P arrival
    i0 = int(round(8.60 * fs)) - t0
    i1 = int(round(11.30 * fs)) - t0
    left, right = c0 * step, (c1 - 1) * step
    bottom, top = (t0 + i0) / fs, (t0 + i1 - 1) / fs

    # 3-12 Hz bandpass and 96th-pct clip strictly for visual wavefield display
    wave_full = z["wave_zoom"].astype(float)
    wave_full -= np.median(wave_full, axis=0, keepdims=True)
    sos = butter(4, (3.0, 12.0), btype="bandpass", fs=fs, output="sos")
    wave_bp = sosfiltfilt(sos, wave_full, axis=0)[i0:i1]
    vmax = np.quantile(np.abs(wave_bp), 0.96)

    pbb = z["prob_bb_zoom"][i0:i1].astype(float)
    pal = z["prob_al_zoom"][i0:i1].astype(float)

    # Exact fractional released P reference and ALL 600 archived peaks
    p_ref_samp = z["P_ref"][c0:c1].astype(np.float64)
    bb_samp = z["bb_picks_zoom"][:, 1].astype(np.float64)
    al_samp = z["al_picks_zoom"][:, 1].astype(np.float64)
    assert len(bb_samp) == 600 and len(al_samp) == 600

    p_ref = p_ref_samp / fs
    t_pick_bb = bb_samp / fs
    t_pick_al = al_samp / fs
    z_dist = np.arange(c0, c1) * step

    # Exact sample-level residuals (matching ±10.0 samples = ±0.1 s exactly)
    d_bb_samp = bb_samp - p_ref_samp
    d_al_samp = al_samp - p_ref_samp
    n_bb_10 = int(np.sum(np.abs(d_bb_samp) <= 10.0))
    n_al_10 = int(np.sum(np.abs(d_al_samp) <= 10.0))
    assert n_bb_10 == 155 and n_al_10 == 286, (n_bb_10, n_al_10)

    res_bb = d_bb_samp / fs
    res_al = d_al_samp / fs
    med_bb = float(np.median(res_bb))
    med_al = float(np.median(res_al))

    fig = plt.figure(figsize=(6.55, 4.95), dpi=300)
    gs_top = GridSpec(1, 3, left=0.078, right=0.985, top=0.815, bottom=0.405, wspace=0.09)
    gs_bot = GridSpec(1, 1, left=0.078, right=0.985, top=0.270, bottom=0.092)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs_top[0, 2], sharey=ax_a)
    ax_d = fig.add_subplot(gs_bot[0, 0])

    # (a) Bandpassed submarine DAS gather (display-only 3-12 Hz)
    im_w = ax_a.imshow(
        wave_bp, origin="lower", aspect="auto", cmap="RdBu_r",
        vmin=-vmax, vmax=vmax, extent=[left, right, bottom, top],
        interpolation="bilinear", rasterized=True
    )
    ax_a.plot(z_dist, p_ref, color="white", lw=1.7, alpha=0.85, zorder=4)
    ax_a.plot(z_dist, p_ref, color=C_RED, lw=0.95, zorder=5, label="Released P ref.")
    ax_a.set_xlim(left, right)
    ax_a.set_ylim(bottom, top)
    ax_a.set_xticks([29, 31, 33])
    ax_a.set_yticks([9.0, 9.5, 10.0, 10.5, 11.0])
    ax_a.set_ylabel("Time in recording (s)")
    ax_a.set_xlabel("Distance along KKFLS (km)")
    ax_a.set_title("(a) DAS wavefield (3–12 Hz)", loc="left", fontweight="normal", pad=5)
    leg_a = ax_a.legend(loc="upper right", frameon=True, fancybox=False, facecolor="white",
                        framealpha=0.95, edgecolor=C_INK, fontsize=6.5, handlelength=1.4, borderpad=0.35)
    leg_a.get_frame().set_linewidth(0.45)
    box_ax(ax_a)

    cax_w = fig.add_axes([0.078, 0.910, 0.272, 0.015])
    cb_w = fig.colorbar(im_w, cax=cax_w, orientation="horizontal")
    cb_w.set_ticks([-vmax, 0, vmax])
    cb_w.set_ticklabels(["−1", "0", "+1"])
    cb_w.ax.tick_params(labelsize=6.5, pad=1.5, length=2.2, direction="out")
    cb_w.ax.xaxis.set_label_position("top")
    cb_w.set_label("Normalised DAS amplitude (display)", fontsize=6.9, labelpad=2.5, color=C_INK)
    cb_w.outline.set_linewidth(0.55)

    # (b) Adapted backbone P probability map + all 600 archived peaks
    im_p = ax_b.imshow(
        pbb, origin="lower", aspect="auto", cmap="Blues",
        vmin=0.0, vmax=0.85, extent=[left, right, bottom, top],
        interpolation="bilinear", rasterized=True
    )
    ax_b.plot(z_dist, p_ref, color=C_RED, lw=0.9, ls="--", zorder=4)
    ax_b.plot(z_dist, t_pick_bb, color=C_INK, lw=0.85, zorder=5)
    ax_b.set_xlim(left, right)
    ax_b.set_xticks([29, 31, 33])
    ax_b.set_xlabel("Distance along KKFLS (km)")
    ax_b.set_title("(b) Adapted backbone", loc="left", fontweight="normal", pad=5)
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.text(0.04, 0.94, f"{n_bb_10} / 600 within ±0.1 s\nMedian: {med_bb:+.3f} s",
              transform=ax_b.transAxes, fontsize=6.7, color=C_INK, va="top", ha="left")
    box_ax(ax_b)

    # (c) Aligned E2 P probability map + all 600 archived peaks
    ax_c.imshow(
        pal, origin="lower", aspect="auto", cmap="Blues",
        vmin=0.0, vmax=0.85, extent=[left, right, bottom, top],
        interpolation="bilinear", rasterized=True
    )
    ax_c.plot(z_dist, p_ref, color=C_RED, lw=0.9, ls="--", zorder=4)
    ax_c.plot(z_dist, t_pick_al, color=C_INK, lw=0.85, zorder=5)
    ax_c.set_xlim(left, right)
    ax_c.set_xticks([29, 31, 33])
    ax_c.set_xlabel("Distance along KKFLS (km)")
    ax_c.set_title("(c) Aligned E2", loc="left", fontweight="normal", pad=5)
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_c.text(0.04, 0.94, f"{n_al_10} / 600 within ±0.1 s (+{n_al_10 - n_bb_10})\nMedian: {med_al:+.3f} s",
              transform=ax_c.transAxes, fontsize=6.7, color=C_INK, va="top", ha="left")
    box_ax(ax_c)

    cax_p = fig.add_axes([0.455, 0.910, 0.445, 0.015])
    cb_p = fig.colorbar(im_p, cax=cax_p, orientation="horizontal")
    cb_p.set_ticks([0.0, 0.3, 0.6, 0.85])
    cb_p.set_ticklabels(["0.0", "0.3", "0.6", "0.85"])
    cb_p.ax.tick_params(labelsize=6.5, pad=1.5, length=2.2, direction="out")
    cb_p.ax.xaxis.set_label_position("top")
    cb_p.set_label("P probability  ·  dashed red = reference, solid black = interval pick",
                   fontsize=6.8, labelpad=2.5, color=C_INK)
    cb_p.outline.set_linewidth(0.55)

    # (d) Full-range distribution across ALL 600 archived peaks with BOTH -0.10 s and +0.10 s boundaries
    grid = np.linspace(-0.58, 0.28, 600)
    kde_b = gaussian_kde(res_bb, bw_method=0.14)(grid)
    kde_a = gaussian_kde(res_al, bw_method=0.14)(grid)

    ax_d.axvspan(-0.10, 0.10, color=C_TOL, zorder=0)
    ax_d.axvline(-0.10, color=C_GREY, lw=0.75, ls="--", zorder=1)
    ax_d.axvline(0.10, color=C_GREY, lw=0.75, ls="--", zorder=1)
    ax_d.axvline(0.0, color=C_RED, lw=0.80, ls=":", zorder=1)

    ax_d.fill_between(grid, 0, kde_b, color="#BDBDBD", alpha=0.22, zorder=2)
    ax_d.fill_between(grid, 0, kde_a, color=C_BLUE, alpha=0.15, zorder=2.5)

    ax_d.plot(grid, kde_b, color=C_INK, lw=1.15, ls="--", zorder=3,
              label=f"Adapted backbone (all 600 ch.; {n_bb_10}/600 in ±0.1 s, med. {med_bb:+.3f} s)")
    ax_d.plot(grid, kde_a, color=C_BLUE, lw=1.45, ls="-", zorder=4,
              label=f"Aligned E2 (all 600 ch.; {n_al_10}/600 in ±0.1 s, med. {med_al:+.3f} s)")

    ax_d.axvline(med_bb, color=C_INK, lw=0.65, ls=":", ymin=0, ymax=0.58, zorder=3)
    ax_d.axvline(med_al, color=C_BLUE, lw=0.80, ls=":", ymin=0, ymax=0.72, zorder=4)

    ax_d.text(-0.05, 10.6, "±0.1 s\nwindow", fontsize=6.4, color=C_GREY, ha="center", va="top", linespacing=1.1)
    ax_d.text(-0.46, 2.3, "50 early picks per model\nnear 30 km",
              fontsize=6.3, color=C_GREY, ha="center", va="bottom", linespacing=1.15)

    ax_d.set_xlim(-0.58, 0.27)
    ax_d.set_ylim(0, 11.4)
    ax_d.set_xticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
    ax_d.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if np.isclose(v, 0) else f"{v:+.1f}".replace("-", "−")))
    ax_d.set_yticks([0, 4, 8])
    ax_d.set_xlabel(r"P arrival residual, $t_{\mathrm{pick}} - t_{\mathrm{ref}}$ (s)")
    ax_d.set_ylabel("Density")
    ax_d.set_title("(d) P timing residuals across 600 channels", loc="left", fontweight="normal", pad=5)
    ax_d.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.9)
    box_ax(ax_d)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig1.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig1.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig1.pdf and Fig1.png in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 1.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    OUT = parser.parse_args().out_dir
    main()
