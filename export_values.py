"""Export numeric coordinates underlying the manuscript plots for editing and checks."""

import csv
import sys
from pathlib import Path

import numpy as np

from redraw import ROOT  # isort: skip

from bias import audit_trace
from check_fig5 import load_case
from fields import p_data, residual_counts
from interval import weak_blocks
from network import s_episode
from picker.readout import interval_peaks
from style import load
from summary import phase_data, ranked

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "plot_values"
out.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    n = 0
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            assert len(row) == len(header)
            w.writerow(
                [
                    format(float(v), ".12g") if isinstance(v, (float, np.floating)) else v
                    for v in row
                ]
            )
            n += 1
    print(name, n)
    assert n > 0


def delta(a, b):
    if a and b:
        return "both"
    if a:
        return "lost"
    if b:
        return "gained"
    return "neither"


fields = [
    "earthquake",
    "cable",
    "channel",
    "distance_km",
    "reference_s",
    "adapted_pick_s",
    "aligned_pick_s",
    "adapted_residual_ms",
    "aligned_residual_ms",
    "match_at_100_ms",
]
x, step, _, r, tp, off, hit = p_data()
write(
    "Fig1_weak_P",
    fields,
    [
        (
            11731031,
            "KKFLS",
            i + 3000,
            x[i],
            r[i],
            tp[0, i],
            tp[1, i],
            off[0, i],
            off[1, i],
            delta(*hit[:, i]),
        )
        for i in range(len(x))
    ],
)
# Split the boundary at +100 ms according to the inclusive matching rule.
hist = []
for model, row in zip(["backbone", "temporal_sampling"], off):
    edges, counts, good = residual_counts(row)
    for l, r, n, b in zip(edges, edges[1:], counts, good):
        hist.append((model, l, r, int(l != 100), int(r == 100), n, int(b)))
write(
    "Fig1cd_histograms",
    [
        "model",
        "left_ms",
        "right_ms",
        "includes_left",
        "includes_right",
        "channels",
        "within_100_ms",
    ],
    hist,
)
q = load("feature_query")
pP, pS = q["time_probabilities"][1:]
picks_P, picks_S = map(interval_peaks, (pP, pS))
write(
    "Fig2a_P_S",
    ["sample", "time_s", "P_probability", "S_probability", "P_pick", "S_pick"],
    [(t, t / 100, a, b, int(t in picks_P), int(t in picks_S)) for t, (a, b) in enumerate(zip(pP, pS))],
)
z, geo = audit_trace()
raw = load("five_column_example")
write(
    "Fig2b_feature_traces",
    ["channel", "E2_column_offset", "step_from_query", "time_s", "V1"],
    [
        (
            ch,
            raw["columns"][i],
            j,
            geo["query_time_s"] + float(j) * 0.16,
            raw["value_traces"][i, m],
        )
        for i, ch in enumerate(geo["channel"])
        for m, j in enumerate(raw["steps"])
    ],
)
heads = []
for h in range(4):
    for j, ch in enumerate(geo["channel"]):
        heads.append(
            [
                h + 1,
                ch,
                z["offsets"][j],
                int(j != 2),
                z["times"][h, j],
                z["shift"][h, j] * 0.16,
                z["dots"][h, j],
                z["bias"][h, j],
                z["relative"][h, j],
                z["scores"][h, j],
                z["weights"][h, j],
                *z["values"][h, j],
            ]
        )
write(
    "Fig2b_attention",
    [
        "head",
        "channel",
        "E2_column_offset",
        "mask",
        "read_time_s",
        "offset_s",
        "scaled_dot_product",
        "bias",
        "relative_bias",
        "score",
        "weight",
    ]
    + [f"V{i + 1}" for i in range(8)],
    heads,
)
write(
    "Sec3_interpolation",
    ["E2_grid_row", "time_s", "coefficient"]
    + [f"K{i + 1}" for i in range(8)]
    + [f"V{i + 1}" for i in range(8)],
    [
        (54, 8.64, 1 - float(z["kv_alpha"]), *z["kv0"].ravel()),
        (55, 8.80, float(z["kv_alpha"]), *z["kv1"].ravel()),
        ("interpolated", z["times"][0, 4], "", *z["kv2"].ravel()),
    ],
)
idx, p, peaks = s_episode()
selected = interval_peaks(p) + idx[0]
write(
    "Interval_recorded_S",
    ["sample", "time_s", "S_probability", "above_threshold", "local_peak", "selected"],
    [
        (k, k / 100, v, int(v > np.float32(0.3)), int(k in peaks), int(k in selected))
        for k, v in zip(idx, p)
    ],
)
blocks = weak_blocks()
q = blocks[0][1][:, 0]
write(
    "Sec3_channel_1159",
    ["sample", "time_s", "P_probability", "above_threshold", "local_peak", "selected"],
    [
        (k, k / 100, q[k], int(q[k] > np.float32(0.3)), int(k in [810, 825]), int(k == 825))
        for k in range(770, 871)
    ],
)
r4 = []
for c, _, rr, drop, keep in blocks:
    for k, ch in sorted(drop + keep, key=lambda x: (x[1], x[0])):
        diff = k - float(rr[ch - c])
        r4.append(
            (
                ch,
                rr[ch - c] / 100,
                k,
                k / 100,
                diff * 10,
                int((k, ch) in keep),
                int(abs(diff) <= 10),
            )
        )
write(
    "Sec3_two_sections",
    [
        "channel",
        "reference_s",
        "local_peak_sample",
        "local_peak_s",
        "residual_ms",
        "also_selected_by_interval_rule",
        "within_100_ms",
    ],
    r4,
)
chan, probs, refs, dropped, kept = blocks[1]
c = min(ch for k, ch in dropped)
j = c - chan
write(
    "Fig3a_channel_7294",
    [
        "sample",
        "time_s",
        "P_probability",
        "above_threshold",
        "local_peak",
        "interval_peak",
        "reference_s",
    ],
    [
        (
            k,
            k / 100,
            probs[k, j],
            int(probs[k, j] > np.float32(0.30)),
            int((k, c) in kept + dropped),
            int((k, c) in kept),
            refs[j] / 100,
        )
        for k in range(1187, 1295)
    ],
)
write(
    "Fig3bc_picks",
    ["channel", "reference_s", "sample", "time_s", "residual_ms", "interval_peak", "matched_100ms"],
    [r for r in r4 if r[0] >= chan],
)
ev = []
pool = []
for ph in ("P", "S"):
    ids, b, a, n, v, pp = phase_data(ph)
    for i, eq in enumerate(ids):
        ev.append((ph, i + 1, eq, n[i], b[i], a[i], a[i] - b[i], v[i]))
    pool.append(
        (ph, len(n), n.sum(), b.sum(), a.sum(), (v > 0).sum(), (v < 0).sum(), (v == 0).sum(), *pp)
    )
write(
    "Fig4_by_earthquake",
    [
        "weak_phase",
        "rank",
        "earthquake",
        "reference_count",
        "adapted_hits",
        "aligned_hits",
        "net_hits",
        "recall_delta_pp",
    ],
    ev,
)
write(
    "Fig4_pooled",
    [
        "weak_phase",
        "earthquakes",
        "reference_count",
        "adapted_hits",
        "aligned_hits",
        "higher",
        "lower",
        "tie",
        "delta_pp",
        "ci95_low_pp",
        "ci95_high_pp",
    ],
    pool,
)
ids, b, a, d = ranked()
write(
    "Validation_unmatched",
    [
        "rank",
        "earthquake",
        "local_unmatched",
        "interval_unmatched",
        "removed",
        "cumulative_removed_percent",
        "cumulative_local_unmatched_percent",
    ],
    zip(range(1, 45), ids, b, a, d, 100 * np.cumsum(d) / d.sum(), 100 * np.cumsum(b) / b.sum()),
)
s7 = []
for cable, (md, wave, ref, b, a) in load_case().items():
    fs = md["sampling_rate_hz"]
    _, _, start, stop = md["window"]
    for i, c in enumerate(range(start, stop)):
        s7.append(
            (
                11732373,
                cable,
                c,
                c * md["spacing_m"] / 1000,
                float(ref[i]) / fs,
                (float(ref[i]) + b[i]) / fs,
                (float(ref[i]) + a[i]) / fs,
                b[i] * 10,
                a[i] * 10,
                delta(abs(b[i]) <= 10, abs(a[i]) <= 10),
            )
        )
write("Fig5_weak_S", fields, s7)
q = load("feature_readout")
write(
    "Sec3_query_response",
    ["query_time_s", "zero_offsets", "learned_offsets"],
    zip(q["query_time_s"], q["native_context"], q["learned_context"]),
)
boundary = []
for g in (10, 11):
    raw = np.zeros(50, dtype=np.float32)
    raw[10] = 0.60
    raw[11 + g] = 0.85
    picks = interval_peaks(raw)
    for k in range(10, 12 + g):
        boundary.append((g, k, raw[k], int(raw[k] > np.float32(0.30)), int(k in picks)))
write(
    "Interval_gap_checks",
    ["inactive_samples", "sample", "probability", "above_threshold", "selected"],
    boundary,
)
