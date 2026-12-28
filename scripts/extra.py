"""Supplementary figures S1 and S2. Saved reads and threshold cases."""

import numpy as np
from network import s_episode
from picker.readout import interval_peaks
from style import BLACK, BLUE, DASH, GRAY, GREEN, Figure, dots, load, marker, num, read


def figS1():
    q = load("feature_query")
    r = load("feature_readout")
    off = q["offsets"] * 0.16
    t = r["query_time_s"]
    t0 = t[9]
    chan = [str(c) for c in read("Fig2_sample_times.json")["channel"]]
    assert len(t) == 19 and np.isclose(t0, 8.8)
    assert np.all(off[:, 2] == 0) and np.array_equal(np.where(off[:, 4] < 0)[0], [0])
    np.testing.assert_allclose(off[0] + t0, r["learned_times"][:, 9], atol=1e-5)
    for method in ["learned", "native"]:
        np.testing.assert_allclose(
            r[method + "_context"],
            (r[method + "_weights"] * r[method + "_values"]).sum(axis=0),
            atol=1e-5,
        )
    assert np.all(r["paired_P_samples"] == 903)
    u = Figure("S1")
    a = u.ax(43, 23, 204, 155)
    u.tag(4, 10, "a")
    u.leg(
        [
            marker(m, f"H{i + 1}", c, h, 4.65)
            for i, (m, c, h) in enumerate(
                [("o", GREEN, False), ("s", BLACK, True), ("^", BLUE, False), ("D", BLACK, True)]
            )
        ],
        145,
        10,
        handlelength=1.05,
        handletextpad=0.32,
        fontsize=9.2,
        columnspacing=1.12,
    )
    a.axvline(0, c=GRAY, lw=0.67, ls=DASH)
    for i, (m, c, h) in enumerate(
        [("o", GREEN, False), ("s", BLACK, True), ("^", BLUE, False), ("D", BLACK, True)]
    ):
        dots(a, off[i], np.arange(5) + (0.5 - i / 3) * 0.59, c, m, 4.25, h)
    a.set(
        ylim=(-0.54, 4.54),
        yticks=range(5),
        yticklabels=chan,
        xlim=(-0.15, 1.22),
        xticks=[0, 0.3, 0.6, 0.9, 1.2],
        xlabel="Sampling offset (s)",
        ylabel="Fibre channel",
    )
    a.yaxis.labelpad = 1.65
    a.text(0.12, 2, "Fixed at 8.80 s", ha="left", va="center", fontsize=9.15)
    u.tag(261, 10, "b")
    for k, c, yp, lab in [
        ("native", BLACK, 23, "Zero offsets"),
        ("learned", GREEN, 113, "Learned offsets"),
    ]:
        b = u.ax(308, yp, 200, 65)
        vals = r[k + "_context"]
        b.set_title(lab, fontsize=10.25)
        b.set(
            xlim=(7.24, 10.36),
            xticks=[7.36, 8.0, 8.8, 9.6, 10.24],
            ylim=(-0.03, 0.425),
            yticks=[0, 0.2, 0.4],
        )
        b.plot(t, vals, color=c, lw=0.88, marker="o", ms=3.35, mfc="white", mew=0.70)
        dots(b, t0, vals[9], c, "o", 4.8)
        b.vlines(t0, -0.03, vals[9], lw=0.78, linestyles=DASH, colors=GRAY)
        b.text(
            t0 - 0.115, vals[9] + 0.045, num(vals[9]), fontsize=8.6, ha="right", va="bottom", c=c
        )
        b.tick_params(labelbottom=k == "learned")
        if k == "learned":
            b.set_xlabel("Query time (s)")
    u.txt(269, 100, "First weighted component", 9.85, rotation=90)
    u.save()


def figS2():
    idx, p, peaks = s_episode()
    u = Figure("S2")
    u.tag(4, 10, "a")
    a = u.ax(46, 22, 203, 154)
    a.set_title("S probability on channel 3")
    cut = (idx >= 2179) & (idx <= 2205)
    a.plot(idx[cut] / 100, p[cut], color=BLUE, lw=1.04, marker="o", ms=2.85, mew=0)
    for k in peaks:
        x = k / 100
        y = p[idx == k][0]
        accepted = k == 2199
        dots(a, x, y, BLUE, "o", 5.7, not accepted)
        a.text(x, y + 0.004, num(y), fontsize=9.25, color=BLUE, ha="center", va="bottom")
        a.text(
            x,
            0.539,
            ("Selected" if accepted else "Discarded") + f"\n{x:.2f} s",
            fontsize=9.25,
            ha="center",
            va="center",
            linespacing=1.4,
        )
    a.set(
        xlim=(21.78, 22.06),
        ylim=(0.517, 0.60),
        xticks=[21.8, 21.86, 21.93, 21.99, 22.05],
        yticks=[0.52, 0.54, 0.56, 0.58, 0.60],
        xlabel="Time (s)",
        ylabel="Probability",
    )
    u.tag(259, 10, "b")
    u.leg(
        [marker("o", "Discarded", BLACK, True, 5), marker("o", "Selected", BLUE, False, 5)],
        405,
        10,
        handlelength=1.3,
        fontsize=9.45,
    )
    for gap, top in [(10, 22), (11, 105)]:
        b = u.ax(304, top, 203, 71)
        z = np.zeros(50, dtype=np.float32)
        points = [10, 11 + gap]
        z[points] = [0.60, 0.85]
        picks = interval_peaks(z)
        assert list(picks) == ([21] if gap == 10 else [10, 22])
        b.axhline(0.30, color=GRAY, lw=0.75, ls=DASH)
        b.text(16, 0.775, f"{gap} inactive samples", va="center", ha="center", fontsize=9.6)
        for k in points:
            col = BLUE if k in picks else BLACK
            b.vlines(k, 0, z[k], color=col, lw=1.25)
            dots(b, k, z[k], col, "o", 5, k not in picks)
        b.set(
            xlim=(8.75, 23.25),
            ylim=(-0.085, 1),
            yticks=[0, 0.30, 0.60, 0.85],
            yticklabels=["0", "0.30", "0.60", "0.85"],
            xticks=[10, 12, 14, 16, 18, 20, 22],
        )
        b.plot(
            np.arange(11, 11 + gap),
            np.zeros(gap),
            ls="none",
            marker="o",
            mew=0,
            ms=2.5,
            c="#555555",
        )
        b.tick_params(labelbottom=gap == 11)
        if gap == 11:
            b.set_xlabel("Sample index")
    u.txt(266, 99, "Probability", 9.85, rotation=90)
    u.save()
