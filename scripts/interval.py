"""Figure 3. Two peak rules applied to identical P probabilities."""

import json

import numpy as np
from matplotlib.patches import Patch
from picker.readout import interval_peaks
from scipy.ndimage import maximum_filter1d
from style import BLACK, DARK, DASH, DOT, GREEN, Figure, dots, load, marker


def weak_blocks():
    a, b = load("weak_gap"), load("weak_interval")
    first = json.loads(str(a["metadata"]))
    second = json.loads(str(b["metadata"]))
    assert all(
        first[k] == second[k]
        for k in [
            "record",
            "curve",
            "phase",
            "fs",
            "fit",
            "weight_sha256",
            "waveform_sha256",
            "subset",
        ]
    )
    assert first["record"] == "2023-06-10_EventID_11707305_KKFLS" and first["fs"] == 100
    output = []
    for j, z in enumerate((a, b)):
        ch = json.loads(str(z["metadata"]))["first_channel"]
        series = z["probability"]
        ref = z["references"][0]
        np.testing.assert_array_equal(ref, b["ref_P_0"][ch : ch + 13])
        assert series.shape == (12000, 13)
        # Reconstruct the original 21-point, earliest-tie rule and the interval rule.
        loc = set()
        runset = []
        ints = set()
        for i, v in enumerate(series.T):
            points = np.flatnonzero(v > np.float32(0.30))
            runs = np.split(points, np.where(np.diff(points) > 1)[0] + 1)
            runset.extend(runs)
            mask = v == maximum_filter1d(v, 21, mode="constant", cval=-np.inf)
            indexes = (len(v) - np.arange(len(v))) * mask
            survive = (
                mask
                & (indexes == maximum_filter1d(indexes, 21, mode="constant", cval=0))
                & (v > np.float32(0.30))
            )
            loc.update((int(k), ch + i) for k in np.flatnonzero(survive))
            ints.update((int(k), ch + i) for k in interval_peaks(v))
        assert loc == set(map(tuple, z["local"])) and ints == set(map(tuple, z["interval"]))
        assert ints <= loc and (len(loc), len(ints), len(runset)) == [(14, 13, 16), (19, 13, 13)][j]
        assert len({c for t, c in ints if abs(t - ref[c - ch]) <= 10}) == 13
        assert all(abs(t - ref[c - ch]) > 10 for t, c in loc - ints)
        assert all(abs(t - ref[c - ch]) <= 10 for t, c in ints)
        output.append((ch, series, ref, sorted(loc - ints), sorted(ints)))
    return output


def fig3():
    """The first channel with an extra local maximum in the second archived section."""
    first, prob, ref, dropped, kept = weak_blocks()[1]
    channel = min(ch for _, ch in dropped)
    j = channel - first
    trace = prob[:, j]
    x = np.arange(1187, 1295)
    t = x / 100.0
    active = trace[x] > np.float32(0.30)
    assert np.array_equal(x[active], np.arange(1202, 1286))
    assert channel == 7294 and ref[j] == 1241
    assert (1224, channel) in dropped and (1242, channel) in kept
    assert interval_peaks(trace).tolist() == [1242] and trace[1224] < trace[1242]
    offsets = np.asarray([(tt - ref[q - first]) * 10 for tt, q in dropped])
    np.testing.assert_allclose([min(offsets), max(offsets)], [-210, -170])
    assert len(kept) == 13 and len(dropped) == 6

    u = Figure(3)
    u.tag(4, 12, "a")
    u.txt(277, 12, "Two candidate probability peaks in one interval on channel 7294", 11.2)
    a = u.ax(47, 25, 460, 100)
    a.set(
        xlim=(11.87, 12.94),
        ylim=(0.185, 0.615),
        yticks=[0.2, 0.3, 0.4, 0.5, 0.6],
        xticks=[12, 12.2, 12.4, 12.6, 12.8],
        xlabel="Time (s)",
        ylabel="P-wave probability",
    )
    a.plot(t, trace[x], color=BLACK, lw=1.12)
    # The fill visualises the threshold crossing. Only native samples are used for picking.
    a.fill_between(t, 0.3, trace[x], where=active, facecolor="#f0f0f0", interpolate=True, zorder=0)
    a.axhline(0.30, ls=DASH, color="#727272", lw=0.73)
    a.text(11.891, 0.324, r"$\tau=0.30$", fontsize=9.6, c=DARK)
    for ti, label, col, shift in [
        (1224, "Local rule only", DARK, -16),
        (1242, "Both rules", "#006234", 10),
    ]:
        dots(a, ti / 100, trace[ti], DARK if ti == 1224 else GREEN, "o", 6.15, ti == 1224)
        a.annotate(
            label,
            (ti / 100, trace[ti]),
            xytext=(shift, 6),
            ha="center",
            va="bottom",
            textcoords="offset points",
            fontsize=10,
            c=col,
        )

    band, edge = "#e3f2e9", "#738f80"
    u.leg(
        [
            marker("o", "Matched", GREEN, False, 5.25),
            marker("o", "Unmatched", DARK, True, 5.25),
            Patch(fc=band, ec=edge, linewidth=0.64, label="±100 ms window"),
        ],
        277,
        173,
        fontsize=9.6,
        columnspacing=2.45,
        handletextpad=0.55,
    )
    for i in (0, 1):
        left = 47 + 238 * i
        a = u.ax(left, 214, 222, 89)
        u.tag(4 if not i else 283, 193, "bc"[i])
        u.txt(left + 111, 192, ["Local peak selection", "Interval peak selection"][i], 11.25)
        u.txt(left + 111, 205, ["13 matched, 6 unmatched", "13 matched, 0 unmatched"][i], 9.6)
        a.set(
            xlim=(-250, 250),
            xticks=np.arange(-200, 201, 100),
            ylim=(first - 1, first + 13),
            yticks=np.arange(first, first + 13, 3),
        )
        if not i:
            a.set_ylabel("Fibre channel")
        else:
            a.tick_params(labelleft=False)
        a.axvspan(-100, 100, fc=band, ec="none", zorder=-5)
        for t0 in [-100, 100]:
            a.axvline(t0, lw=0.68, ls=DASH, c=edge, zorder=-4)
        a.axhline(channel, lw=0.8, color="#888888", ls=DOT, zorder=-3)
        for points, open_circle in ((kept, False), (dropped, True)):
            if i and open_circle:
                continue
            ix, ch = np.asarray(points).T
            dots(
                a,
                (ix - ref[ch - first]) * 10,
                ch,
                DARK if open_circle else GREEN,
                "o",
                4.9,
                open_circle,
            )
    u.txt(277, 330, "P pick − reference time (ms)", 10.25)
    u.save()
