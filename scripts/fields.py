"""Figures 1 and 5. Recorded gathers and channel-wise timing errors."""

import json

import numpy as np
from check_fig5 import load_case
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.signal import butter, sosfiltfilt
from style import BLUE, DASH, FIELD, Figure, load


def filter_display(w, fs, sl, quantile):
    # Display only. The matching below uses fractional labels in original samples.
    x = w.astype(np.float64)
    x -= np.median(x, axis=0, keepdims=True)
    filt = sosfiltfilt(butter(4, (3, 12), btype="bandpass", fs=fs, output="sos"), x, axis=0)[sl]
    return filt / np.quantile(np.abs(filt), quantile)


def p_data():
    z = load("test_weakP_11731031")
    md = json.loads(str(z["metadata"]))
    fs = md["sampling_rate_hz"]
    step = md["spacing_m"] / 1000
    t0, t1, c0, c1 = md["zoom_bounds"]
    assert (
        md["source_id"] == "11731031" and (t0, t1, c0, c1) == (788, 1249, 3000, 3600) and fs == 100
    )
    sl = slice(860 - t0, 1130 - t0)
    field = filter_display(z["wave_zoom"], fs, sl, 0.96)
    mats = [field] + [z["prob_" + model + "_zoom"][sl].astype(float) for model in ["bb", "al"]]
    ch = np.arange(c0, c1)
    r = z["P_ref"][ch].astype(float)
    points = []
    for model in ["bb", "al"]:
        picks = z[model + "_picks_zoom"]
        np.testing.assert_array_equal(picks[:, 0], ch)
        points.append(picks[:, 1].astype(float))
    off = np.stack(points) - r
    hit = np.abs(off) <= 10
    assert np.array_equal(hit.sum(1), [155, 286]) and np.array_equal(
        np.median(off * 10, axis=1), [120, 95]
    )
    assert (np.sum(hit[1] & ~hit[0]), np.sum(hit[0] & ~hit[1])) == (131, 0)
    assert all(m.shape == (270, 600) for m in mats) and max(m.max() for m in mats[1:]) < 0.85
    return ch * step, step, mats, r / fs, np.array(points) / fs, off * 10, hit


def gather(a, m, t, ch, fs=100):
    """Recorded time increases rightwards. The first channel stays at the bottom."""
    assert m.shape == (len(t), len(ch))
    a.imshow(
        m.T,
        cmap=FIELD,
        origin="lower",
        aspect="auto",
        extent=[t[0] - 0.5 / fs, t[-1] + 0.5 / fs, ch[0] - 0.5, ch[-1] + 0.5],
        interpolation="bilinear",
        vmin=-1,
        vmax=1,
    )
    a.set_xlabel("Time (s)")


def residual_counts(row):
    # 20 ms bins on a common axis. Both boundary values count as matches.
    edges = np.arange(-600, 281, 20, dtype=float)
    ind = np.searchsorted(edges, row, side="right") - 1
    ind[row == 100] -= 1
    assert ind.min() >= 0 and ind.max() < len(edges) - 1
    cnt = np.bincount(ind, minlength=len(edges) - 1)
    good = (edges[:-1] >= -100) & (edges[1:] <= 100)
    assert cnt[good].sum() == np.sum(np.abs(row) <= 100) and cnt.sum() == 600
    return edges, cnt, good


def fig1():
    u = Figure(1)
    _, _, mats, ref, times, off, hit = p_data()
    ch = np.arange(3000, 3600)
    t = np.arange(860, 1130) / 100
    for i, (left, title) in enumerate([(43, "Adapted backbone"), (292, "Temporal sampling")]):
        u.tag(left - 39, 10, "ab"[i])
        a = u.ax(left, 21, 215, 139)
        a.set_title(title)
        gather(a, mats[0], t, ch)
        a.set(xticks=np.arange(9, 11.01, 0.5))
        a.set_yticks([3000, 3100, 3200, 3300, 3400, 3500])
        a.yaxis.labelpad = 1.7
        if not i:
            a.set_ylabel("Fibre channel")
        # Plot the reference as individual samples to retain local jumps.
        for size, fill in [(2.35, "white"), (1.38, "#111111")]:
            a.plot(ref, ch, ls="none", marker="o", ms=size, mew=0, mfc=fill)
        # One dot at each native pick. No joining across the fibre.
        a.plot(times[i], ch, ls="none", marker="o", ms=2.10, mew=0, mfc="#008442")
        a.legend(
            handles=[
                Line2D([], [], color="#008442", marker="o", ms=4, ls="", label="P picks"),
                Line2D([], [], color="#111111", marker="o", ms=3.5, ls="", label="Reference"),
            ],
            loc="upper right",
            fontsize=9,
            handlelength=0.8,
            handletextpad=0.36,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            fancybox=False,
            framealpha=0.97,
        )
        u.tag(left - 39, 201, "cd"[i])
        b = u.ax(left, 211, 215, 111)
        edges, num, hitbins = residual_counts(off[i])
        b.bar(
            edges[:-1],
            num,
            width=np.diff(edges),
            align="edge",
            color=np.where(hitbins, "#007443", "#929292"),
            ec="#2d2d2d",
            lw=0.48,
        )
        b.set(
            xlim=(-580, 270),
            ylim=(0, 163),
            yticks=[0, 50, 100, 150],
            xticks=[-500, -300, -100, 0, 100, 250],
            xlabel="P pick − reference time (ms)",
        )
        if not i:
            b.set_ylabel("Channel count")
        b.text(
            0.037,
            0.922,
            f"{hit[i].sum()}/600 within ±100 ms",
            transform=b.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            color="#006234",
        )
        b.text(
            0.037,
            0.777,
            f"Median {np.median(off[i]):+.0f} ms",
            transform=b.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
        )
    u.save()


def s_fields():
    for i, (cable, (md, wave, refs, b, a)) in enumerate(load_case().items()):
        fs = md["sampling_rate_hz"]
        t0, _, lo, hi = md["window"]
        ch = np.arange(lo, hi)
        start = [2005, 2305][i]
        native = np.arange(start, start + 131)
        crop = filter_display(wave, fs, slice(start - t0, start + 131 - t0), 0.98)
        hits = np.abs(np.stack((b, a))) <= 10
        assert tuple(hits.sum(1)) == [(132, 162), (82, 117)][i]
        assert (np.sum(hits[1] & ~hits[0]), np.sum(hits[0] & ~hits[1])) == [(33, 3), (35, 0)][i]
        yield cable, native / fs, ch, crop, refs / fs, np.stack([b, a]) * 10, hits


def fig5():
    u = Figure(5)
    for i, (cable, t, ch, crop, ref, rows, hits) in enumerate(s_fields()):
        top = [33, 188][i]
        a = u.ax(45, top, 155, 108)
        u.tag(4, top - 20, "ad"[i])
        u.txt(122.5, top - 16, cable + " wavefield", 10.75)
        gather(a, crop, t, ch)
        a.set(
            xticks=np.arange(20.2 if i == 0 else 23.2, 21.3 if i == 0 else 24.3, 0.3),
            yticks=[3400, 3450, 3500, 3550] if i == 0 else [1240, 1280, 1320, 1360],
            ylabel="Fibre channel",
        )
        if i == 0:
            a.set_xlabel("")
        a.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        a.plot(
            ref,
            ch,
            c=BLUE,
            lw=1.2,
            path_effects=[pe.Stroke(linewidth=2.35, foreground="white"), pe.Normal()],
            label="S reference",
        )
        a.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="none",
            fancybox=False,
            framealpha=0.97,
            fontsize=8.35,
            handlelength=1.18,
            handletextpad=0.4,
        )
        for j, lab in enumerate(["Adapted backbone", "Temporal sampling"]):
            x = [221.5, 373.5][j]
            b = u.ax(x, top, 137, 108)
            u.tag(x - 13.5, top - 22, ["bc", "ef"][i][j])
            u.txt(x + 68.5, top - 22, lab, 10.25)
            u.txt(x + 68.5, top - 9, f"{hits[j].sum()} of {len(ch)} matched", 9.1)
            for lim in (-100, 100):
                b.axvline(lim, color="#9c9c9c", lw=0.72, ls=DASH)
            for sel, c in [(~hits[j], "#8a8a8a"), (hits[j], BLUE)]:
                b.plot(
                    rows[j, sel],
                    ch[sel],
                    ls="none",
                    marker="o",
                    ms=2.55,
                    mew=0,
                    color=c,
                    clip_on=False,
                )
            b.set(
                ylim=(ch[0] - 0.5, ch[-1] + 0.5),
                yticks=a.get_yticks(),
                xticks=[-200, -100, 0, 100],
                xlim=(-300, 155),
            )
            b.tick_params(labelleft=False)
        if i:
            u.txt(366, top + 132, "S pick − reference time (ms)", 9.85)
    u.save()
