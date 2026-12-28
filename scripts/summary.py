"""Figure 4. Test recall and the validation counts retained in the text."""

from collections import defaultdict

import numpy as np
from check_fig5 import event_data
from matplotlib.lines import Line2D
from style import num, marker, DASH, BLACK, BLUE, DARK, GREEN, Figure, dots, read, records


def phase_data(phase):
    ev = event_data(phase)
    ids = sorted(ev, key=lambda k: (ev[k][1] - ev[k][0]) / ev[k][2])
    h0, h1, n = np.array([ev[k] for k in ids], dtype=np.int64).T
    diff = h1 - h0
    gains = 100 * diff / n
    sm = read("shared_readout_summary.json")
    assert sm["bootstrap"]["unit"] == "earthquake" and sm["bootstrap"]["draws"] == 10000
    pp = np.array(sm["full_minus_comparator_under_interval"]["adapted"][f"weak_{phase}_R10"])
    assert abs(pp[0] - 100 * diff.sum() / n.sum()) < 1e-7
    assert (np.sum(diff > 0), np.sum(diff < 0), np.sum(diff == 0), n.sum(), diff.sum()) == {
        "P": (12, 2, 0, 53585, 1019),
        "S": (17, 14, 3, 52530, 426),
    }[phase]
    return ids, h0, h1, n, gains, pp


def ranked():
    g = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    matches = defaultdict(set)
    for r in records("development_record_counts.csv"):
        if r["method"] in ("ALIGNED", "EPISODE_APEX"):
            g[r["source"]][int(r["method"] == "EPISODE_APEX")] += int(r["known_unmatched"])
            matches[r["source"]].add((r["method"], r["seed"]))
    assert all(len(v) == 6 for v in matches.values())
    ids = sorted(g, key=lambda k: (g[k][1] - g[k][0], k))
    local, interval = np.array([g[k] for k in ids]).T
    removed = local - interval
    assert len(ids) == 44 and ids[0] == "11733356"
    assert (removed.sum(), removed[0], sum(removed > 0), sum(removed == 0)) == (
        29047,
        14610,
        29,
        15,
    )
    assert local.sum() == 93538 and round(local[0] / local.sum() * 100, 1) == 29.5
    return ids, local, interval, removed


def vertical_offsets(values, width, xlim, separation):
    """Pack circles in display points. Never change their horizontal data positions."""
    xs = (np.asarray(values) - xlim[0]) * width / (xlim[1] - xlim[0])
    assert np.all(np.diff(xs) >= 0)
    ys = []
    for j, x in enumerate(xs):
        nearby = [(x - x0, y) for x0, y in zip(xs[:j], ys) if x - x0 < separation]
        candidates = [0.0] + [
            y + sign * np.sqrt(separation**2 - dx**2) for dx, y in nearby for sign in (-1, 1)
        ]
        for trial in sorted(candidates, key=abs):
            if all(dx**2 + (trial - y) ** 2 >= separation**2 - 1e-6 for dx, y in nearby):
                ys.append(trial)
                break
    assert len(xs) == len(ys)
    return np.asarray(ys)


def fig4():
    """One signed difference per earthquake and pooled paired-bootstrap estimates."""
    u = Figure(4)
    left, width, top, height = 117, 388.8, 39, 136
    a = u.ax(left, top, width, height)
    lim = (-6.8, 6.8)
    ticks = np.arange(-6, 7, 2)
    a.set(xlim=lim, ylim=(0, height), yticks=[], xticks=ticks)
    a.set_xticklabels([num(k, 0, plus=k > 0) for k in ticks])
    a.axvline(0, c="#737373", ls=DASH, lw=0.8, zorder=0)
    a.axhline(height / 2, lw=0.6, c="#c5c5c5", zorder=-1)
    for pos, label in [(-3.45, "Lower recall"), (0, "No change"), (3.45, "Higher recall")]:
        a.text(pos, height + 9, label, ha="center", va="center", color=DARK, fontsize=9.9)
    for i, (ph, c) in enumerate([("P", GREEN), ("S", BLUE)]):
        _, _, _, _, change, pooled = phase_data(ph)
        y = (0.75 - 0.5 * i) * height
        dy = vertical_offsets(change, width, lim, 7.62)
        assert min(dy) > -13 and max(dy) < 18
        dots(a, change, y + 8 + dy, c, "o", 5.95)
        m, lo, hi = pooled
        ctr = y - 17
        a.plot([lo, hi], [ctr] * 2, lw=1.34, c=BLACK, solid_capstyle="butt")
        a.vlines([lo, hi], ctr - 3.5, ctr + 3.5, lw=1, color=BLACK)
        dots(a, m, ctr, BLACK, "D", 6.3)
        a.text(hi + 0.32, ctr, num(m, 2, True), ha="left", va="center", fontsize=10.3, color=BLACK)
        u.txt(106, top + height - y - 8, "Weak " + ph, 11.55, ha="right", c=c)
        u.txt(
            106,
            top + height - y + 8,
            f"{(change > 0).sum()} of {len(change)} improved",
            9.65,
            ha="right",
        )
    u.txt(
        left + width / 2, 205, "Change in recall with temporal sampling (percentage points)", 10.2
    )
    u.leg(
        [
            marker("o", "One earthquake", DARK, False, 5.45),
            Line2D(
                [],
                [],
                color=BLACK,
                linewidth=1.35,
                marker="D",
                mfc=BLACK,
                ms=5.8,
                label="Pooled change (95% CI)",
            ),
        ],
        270,
        10,
        fontsize=9.8,
        columnspacing=2.55,
        handletextpad=0.52,
        handlelength=2.25,
    )
    u.save()
