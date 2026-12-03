#!/usr/bin/env python3
"""Figure 5 (Computers & Geosciences native style — revised per reviewer items):
Failure diagnostic on validation earthquake 11710846 (KKFLS, 20 June 2023).
ALL 83 released S references in the 512-channel crop (ch. 3283-3794) are shown using a clean broken
distance axis so BOTH the 82 contiguous labelled channels (33.37-34.16 km, broken cleanly at unlabelled
ch. 3548!) AND isolated channel 3794 (36.31 km) appear in frame:
  Backbone:   83/83 (82+1) within ±0.1 s
  Aligned E2: 12/83 (11+1) within ±0.1 s
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.3,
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


def plot_segmented(ax, chs, xs, ys, **kwargs):
    """Plot curves broken wherever adjacent labelled channels have a gap (>1 channel)."""
    if len(chs) == 0:
        return
    breaks = np.where(np.diff(chs) > 1)[0] + 1
    segs = np.split(np.arange(len(chs)), breaks)
    lbl = kwargs.pop("label", None)
    for k, seg in enumerate(segs):
        kw = dict(kwargs)
        if k == 0 and lbl is not None:
            kw["label"] = lbl
        if len(seg) == 1:
            ax.scatter(xs[seg], ys[seg], s=18, color=kw.get("color", C_INK), zorder=kw.get("zorder", 5))
        else:
            ax.plot(xs[seg], ys[seg], **kw)


def add_break_marks(ax_l, ax_r):
    d = 0.018
    kw = dict(color=C_INK, lw=0.7, clip_on=False)
    ax_l.plot((1 - d, 1 + d), (-d, +d), transform=ax_l.transAxes, **kw)
    ax_l.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_l.transAxes, **kw)
    ax_r.plot((-d * 4, +d * 4), (-d, +d), transform=ax_r.transAxes, **kw)
    ax_r.plot((-d * 4, +d * 4), (1 - d, 1 + d), transform=ax_r.transAxes, **kw)


def main():
    set_journal_style()

    z = np.load(DATA / "development_event.npz", allow_pickle=True)
    meta = json.loads(str(z["metadata"]))
    fs = float(meta["sampling_rate_hz"])
    step = float(meta["spacing_m"]) / 1000.0
    t0, t1, c0, c1 = [int(v) for v in z["bounds"]]

    wave = z["waveform"].astype(float)
    wave -= np.median(wave, axis=0, keepdims=True)
    vmax = np.quantile(np.abs(wave), 0.96)

    ref = z["S"].astype(float)
    picks_bb = z["backbone"].astype(int)
    picks_al = z["alignment"].astype(int)
    dist = np.arange(len(ref)) * step

    ch_b, tk_b = picks_bb.T
    ok_b = np.isfinite(ref[ch_b])
    chs_b = ch_b[ok_b]
    d_b = dist[chs_b]
    t_ref_b = ref[chs_b] / fs
    t_pk_b = tk_b[ok_b] / fs
    r_b = (tk_b[ok_b] - ref[chs_b]) / fs

    ch_a, tk_a = picks_al.T
    ok_a = np.isfinite(ref[ch_a])
    chs_a = ch_a[ok_a]
    d_a = dist[chs_a]
    t_pk_a = tk_a[ok_a] / fs
    r_a = (tk_a[ok_a] - ref[chs_a]) / fs

    # Verify exact 83 references (82 contiguous + 1 isolated ch 3794)
    assert len(chs_b) == 83 and len(chs_a) == 83
    assert int(np.sum(np.abs(r_b) <= 0.10)) == 83
    assert int(np.sum(np.abs(r_a) <= 0.10)) == 12

    # Sub-slices of wavefield for main contiguous window [33.25..34.30 km] and isolated right strip [36.22..36.32 km]
    it0 = max(0, int(21.15 * fs) - t0)
    it1 = min(t1 - t0, int(22.65 * fs) - t0)
    def slice_w(km_lo, km_hi):
        ic0 = max(0, int(km_lo / step) - c0)
        ic1 = min(c1 - c0, int(np.ceil(km_hi / step)) - c0 + 1)
        return wave[it0:it1, ic0:ic1], [(c0 + ic0) * step, (c0 + ic1 - 1) * step, (t0 + it0) / fs, (t0 + it1 - 1) / fs]

    w_main, ext_main = slice_w(33.22, 34.32)
    w_edge, ext_edge = slice_w(36.18, 36.32)

    m_b_main = chs_b < 3700
    m_b_edge = chs_b >= 3700
    m_a_main = chs_a < 3700
    m_a_edge = chs_a >= 3700

    fig = plt.figure(figsize=(6.55, 2.90), dpi=300)
    # Panel (a): broken gather (main 82 ch + narrow strip for ch 3794)
    ax_a1 = fig.add_axes([0.078, 0.175, 0.285, 0.71])
    ax_a2 = fig.add_axes([0.371, 0.175, 0.045, 0.71], sharey=ax_a1)
    # Panel (b): broken residual profile (main 82 ch + narrow strip for ch 3794)
    ax_b1 = fig.add_axes([0.512, 0.175, 0.268, 0.71])
    ax_b2 = fig.add_axes([0.788, 0.175, 0.045, 0.71], sharey=ax_b1)
    # Panel (c): marginal vertical PDF over ALL 83 references
    ax_c  = fig.add_axes([0.855, 0.175, 0.130, 0.71], sharey=ax_b1)

    # =========================================================================
    # (a) Weak S gather with broken axis showing ALL 83 references (82 + ch. 3794)
    # =========================================================================
    ax_a1.imshow(w_main, origin="lower", aspect="auto", cmap="RdBu_r",
                 vmin=-vmax * 1.15, vmax=vmax * 1.15, alpha=0.86,
                 extent=ext_main, interpolation="bilinear", rasterized=True)
    plot_segmented(ax_a1, chs_b[m_b_main], d_b[m_b_main], t_ref_b[m_b_main], color="white", lw=2.0, alpha=0.85, zorder=3)
    plot_segmented(ax_a1, chs_b[m_b_main], d_b[m_b_main], t_ref_b[m_b_main], color=C_RED, lw=1.15, zorder=4, label="Released S ref.")
    plot_segmented(ax_a1, chs_b[m_b_main], d_b[m_b_main], t_pk_b[m_b_main], color=C_INK, lw=0.95, ls="--", zorder=5, label="Adapted backbone")
    plot_segmented(ax_a1, chs_a[m_a_main], d_a[m_a_main], t_pk_a[m_a_main], color=C_BLUE, lw=1.15, zorder=6, label="Aligned E2")
    ax_a1.set_xlim(33.25, 34.30)
    ax_a1.set_ylim(21.15, 22.65)
    ax_a1.set_xticks([33.4, 33.7, 34.0])
    ax_a1.set_yticks([21.4, 21.8, 22.2, 22.6])
    ax_a1.set_ylabel("Time in recording (s)")
    ax_a1.set_xlabel("Distance along KKFLS (km)")
    ax_a1.set_title("(a) Weak S gather (eq. 11710846, 83 refs)", loc="left", fontweight="normal", pad=5)
    leg_a = ax_a1.legend(loc="lower left", frameon=True, fancybox=False, facecolor="white",
                         framealpha=0.95, edgecolor=C_INK, fontsize=6.0, handlelength=1.4, borderpad=0.28)
    leg_a.get_frame().set_linewidth(0.45)

    ax_a2.imshow(w_edge, origin="lower", aspect="auto", cmap="RdBu_r",
                 vmin=-vmax * 1.15, vmax=vmax * 1.15, alpha=0.86,
                 extent=ext_edge, interpolation="bilinear", rasterized=True)
    x_iso = float(d_b[m_b_edge][0])
    y_ref_iso = float(t_ref_b[m_b_edge][0])
    ax_a2.scatter([x_iso], [float(t_pk_b[m_b_edge][0])], s=20, marker="o", fc="white", ec=C_INK, lw=0.85, zorder=5)
    ax_a2.scatter([x_iso], [float(t_pk_a[m_a_edge][0])], s=24, marker="D", fc=C_BLUE, ec="white", lw=0.45, zorder=6)
    ax_a2.scatter([x_iso], [y_ref_iso], s=18, marker="o", fc=C_RED, ec="white", lw=0.55, zorder=7)
    ax_a2.set_xlim(36.24, 36.36)
    ax_a2.set_xticks([36.31])
    ax_a2.set_xticklabels(["36.3"], fontsize=6.8)
    ax_a2.text(36.30, 22.58, "ch.\n3794", fontsize=5.6, color=C_INK, ha="center", va="top",
               bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.82))
    plt.setp(ax_a2.get_yticklabels(), visible=False)

    ax_a1.spines["right"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a1.tick_params(top=True, right=False)
    ax_a2.tick_params(top=True, left=False, right=True)
    add_break_marks(ax_a1, ax_a2)

    # =========================================================================
    # (b) Channel-wise residuals across ALL 83 references (broken across unlabelled gaps!)
    # =========================================================================
    for ax in (ax_b1, ax_b2):
        ax.axhspan(-0.10, 0.10, color=C_TOL, zorder=0)
        ax.axhline(0.10, color=C_GREY, lw=0.75, ls="--", zorder=1)
        ax.axhline(0.0, color=C_RED, lw=0.75, ls=":", zorder=1)

    # Break cleanly at ch. 3548 (gap between 3547 and 3549)
    plot_segmented(ax_b1, chs_b[m_b_main], d_b[m_b_main], r_b[m_b_main],
                   color=C_INK, lw=0.78, marker="o", ms=2.4, mfc="white", mec=C_INK, mew=0.65,
                   zorder=3, label="Backbone: 83/83 (82+1) in ±0.1 s")
    plot_segmented(ax_b1, chs_a[m_a_main], d_a[m_a_main], r_a[m_a_main],
                   color=C_BLUE, lw=0.82, marker="D", ms=2.4, mfc=C_BLUE, mec="white", mew=0.28,
                   zorder=4, label="Aligned E2: 12/83 (11+1) in ±0.1 s")

    ax_b2.scatter([x_iso], [float(r_b[m_b_edge][0])], s=20, marker="o", fc="white", ec=C_INK, lw=0.75, zorder=4)
    ax_b2.scatter([x_iso], [float(r_a[m_a_edge][0])], s=20, marker="D", fc=C_BLUE, ec="white", lw=0.35, zorder=5)

    ax_b1.set_xlim(33.30, 34.23)
    ax_b1.set_ylim(-0.11, 0.21)
    ax_b1.set_xticks([33.4, 33.7, 34.0])
    ax_b1.set_yticks([-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
    ax_b1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if np.isclose(v, 0) else f"{v:+.2f}".replace("-", "−")))
    ax_b1.set_xlabel("Distance along KKFLS (km)")
    ax_b1.set_ylabel("S pick residual (s)")
    ax_b1.set_title("(b) Residuals (±0.5 s: both 83/83)", loc="left", fontweight="normal", pad=5)
    leg_b = ax_b1.legend(loc="lower left", frameon=True, fancybox=False, facecolor="white",
                         framealpha=0.95, edgecolor=C_INK, fontsize=5.8, handletextpad=0.3, borderpad=0.25)
    leg_b.get_frame().set_linewidth(0.45)

    ax_b2.set_xlim(36.24, 36.36)
    ax_b2.set_xticks([36.31])
    ax_b2.set_xticklabels(["36.3"], fontsize=6.8)
    ax_b2.text(36.30, 0.198, "ch.\n3794", fontsize=5.6, color=C_GREY, ha="center", va="top")
    plt.setp(ax_b2.get_yticklabels(), visible=False)

    ax_b1.spines["right"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b1.tick_params(top=True, right=False)
    ax_b2.tick_params(top=True, left=False, right=True)
    add_break_marks(ax_b1, ax_b2)

    # =========================================================================
    # (c) Marginal vertical residual PDF over ALL 83 references
    # =========================================================================
    ygrid = np.linspace(-0.11, 0.21, 300)
    kb = gaussian_kde(r_b, bw_method=0.30)(ygrid)
    ka = gaussian_kde(r_a, bw_method=0.30)(ygrid)

    ax_c.axhspan(-0.10, 0.10, color=C_TOL, zorder=0)
    ax_c.axhline(0.10, color=C_GREY, lw=0.75, ls="--", zorder=1)
    ax_c.axhline(0.0, color=C_RED, lw=0.75, ls=":", zorder=1)

    ax_c.fill_betweenx(ygrid, 0, kb, color="#BDBDBD", alpha=0.32, zorder=2)
    ax_c.plot(kb, ygrid, color=C_INK, lw=1.0, ls="--", zorder=3)
    ax_c.fill_betweenx(ygrid, 0, ka, color=C_BLUE, alpha=0.22, zorder=4)
    ax_c.plot(ka, ygrid, color=C_BLUE, lw=1.25, zorder=5)

    ax_c.text(max(ka) * 0.56, 0.175, "Med.\n+0.135 s", fontsize=6.0, color=C_BLUE, ha="center", linespacing=1.08)
    ax_c.text(max(kb) * 0.56, 0.008, "Med.\n+0.070 s", fontsize=6.0, color=C_INK, ha="center", linespacing=1.08)

    ax_c.set_xlim(0, max(kb.max(), ka.max()) * 1.20)
    ax_c.set_xticks([])
    ax_c.set_xlabel("Density")
    ax_c.set_title("(c) Residual PDF", loc="left", fontweight="normal", pad=5)
    plt.setp(ax_c.get_yticklabels(), visible=False)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color(C_INK)
    ax_c.tick_params(top=True, right=True, direction="in")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig5.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig5.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig5.pdf and Fig5.png in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 5.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    OUT = parser.parse_args().out_dir
    main()
