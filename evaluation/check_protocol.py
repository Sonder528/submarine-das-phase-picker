"""Verify the training cutoffs, data splits and the comparison with same-time attention."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def background_stop(curves):
    """Exclusive stop in native samples, using all phases in one recording."""
    first = min((np.min(a[np.isfinite(a)]) for a in curves if np.isfinite(a).any()), default=None)
    return 0 if first is None else max(0, math.floor(float(first) - 500))


def channel_grid(curve):
    """Select up to 64 ranks from the finite reference samples in channel order."""
    ids = np.flatnonzero(np.isfinite(curve))
    return ids[np.linspace(0, len(ids) - 1, min(64, len(ids)), dtype=int)]


def decibels(signal, background):
    return 10 * np.log10(np.maximum(signal, 1e-20) / np.maximum(background, 1e-20))


def curve_contrast(waveform, curve, stop):
    """Equation (3) for a 100 Hz [sample, channel] array and fractional reference samples."""
    columns = channel_grid(curve)
    if stop < 256 or not len(columns):
        return None
    values = []
    for c, n in zip(columns, np.floor(curve[columns] + 0.5).astype(int), strict=True):
        window = np.asarray(waveform[max(n - 50, 0) : n + 51, c], dtype=np.float64)
        background = np.asarray(waveform[:stop, c], dtype=np.float64)
        values.append(decibels(np.mean(window**2), np.mean(background**2)))
    return float(np.median(values))


def check_windows():
    # Deliberately asymmetric examples make off-by-one errors visible.
    waveform = np.ones((900, 1))
    arrival = np.array([756.5])
    waveform[807, 0] = 2
    stop = background_stop([np.array([np.nan]), arrival, np.array([830.0])])
    assert stop == 256
    np.testing.assert_allclose(curve_contrast(waveform, arrival, stop), 10 * np.log10(104 / 101))
    assert curve_contrast(waveform, arrival, stop - 1) is None
    assert curve_contrast(waveform, np.array([np.nan]), stop) is None
    waveform[899, 0] = 3
    np.testing.assert_allclose(curve_contrast(waveform, np.array([899]), stop), 10 * np.log10(59 / 51))
    assert curve_contrast(np.zeros_like(waveform), arrival, stop) == 0
    assert channel_grid(np.arange(65)).tolist() == list(range(63)) + [64]
    assert channel_grid(np.array([1, np.nan, 2])).tolist() == [0, 2]


def check_measured_curves(cuts):
    # The released examples contain powers at each sampled channel, not full waveforms.
    cases = [
        ("weak_interval", ""),
        ("weak_test", ""),
        ("test_weakS_11732373", "KKFLS_"),
        ("test_weakS_11732373", "TERRA_"),
    ]
    for example, prefix in cases:
        with np.load(DATA / (example + ".npz"), allow_pickle=False) as z:
            meta = json.loads(str(z[prefix + "metadata"]))
            if prefix:
                phase = "S"
                curve = z[prefix + "S_0"]
                curves = [curve]
                info = meta["contrast"]
            else:
                phase = "P"
                curve = z["ref_P_0"]
                curves = [z[k] for k in z if k.startswith("ref_")]
                info = meta["strength"]["P_0"]
            assert background_stop(curves) == info["safe_prefix_samples"]
            channel, sig, bg, db = z[prefix + "contrast"].T
            np.testing.assert_array_equal(channel_grid(curve), channel)
            np.testing.assert_allclose(decibels(sig, bg), db, atol=1e-12, rtol=0)
            np.testing.assert_allclose(np.median(db), info["contrast_db"], atol=1e-12, rtol=0)
            assert np.median(db) <= cuts[phase]


def weak_counts(rows, field):
    by_record = {}
    for r in rows:
        n = int(r[field])
        assert by_record.setdefault((r["source"], r["record"]), n) == n
    return sum(by_record.values()), len({s for (s, _), n in by_record.items() if n})


def check_groups():
    roster = read("recordings.csv")
    train = {r["record_identifier"]: r for r in roster if r["split"] == "train"}
    contrast = read("weak_training_contrast.csv")
    assert {r["record"] for r in contrast} == set(train) and len(train) == 414
    assert {int(r["chunk"]) for r in roster} == set(range(6))
    assert {int(r["channels"]) for r in roster} == {8530, 8531}
    assert all(
        int(r["samples"]) == 12000
        and float(r["sampling_rate_hz"]) == 100
        and float(r["channel_spacing_m"]) == 9.57
        for r in roster
    )
    assert all((int(r["background_samples"]) >= 256) == bool(r["contrast_db"]) for r in contrast)
    assert all(0 < int(r["grid_channels"]) <= 64 for r in contrast)
    cuts = {}
    for phase, total, eligible, cutoff, dev_n, test_counts in [
        ("P", 205, 159, -4.332808328662595, 14089, (53585, 14)),
        ("S", 490, 434, 1.1094036487530676, 18748, (52530, 34)),
    ]:
        curves = [r for r in contrast if r["curve"].startswith(phase + "_")]
        group = [r for r in curves if r["contrast_db"]]
        assert (len(curves), len(group)) == (total, eligible)
        cut = np.quantile([float(r["contrast_db"]) for r in group], 1 / 3, method="linear")
        np.testing.assert_allclose(cut, cutoff, atol=1e-12, rtol=0)
        cuts[phase] = cut
        refs = PROTOCOL["training_references"]
        assert sum(int(r[phase + "_labels"]) for r in train.values()) == refs["all_" + phase]
        if phase == "P":  # One P curve per labelled recording in this training split.
            assert len({r["record"] for r in group}) == len(group)
            assert (
                sum(int(train[r["record"]]["P_labels"]) for r in group if float(r["contrast_db"]) <= cut)
                == refs["weak_P"]
            )
        assert weak_counts(read("development_record_counts.csv"), f"weak_{phase}_gt")[0] == dev_n
        assert weak_counts(read("shared_readout_counts.csv"), f"weak_{phase}_n") == test_counts
        print(f"Weak {phase} cutoff {cut:+.3f} dB from {eligible}/{total} training curves.")
    check_measured_curves(cuts)


def check_budget_and_contrast():
    steps = defaultdict(dict)
    for r in read("shared_readout_fits.csv"):
        steps[r["model"]][r["fit"]] = int(r["step"])
    validation = defaultdict(set)
    for r in read("sampling_fit_counts.csv"):
        validation[r["method"]].add(r["seed"])
    assert sum(map(len, steps.values())) == 14
    assert len(validation) == 4 and all(len(v) == 3 for v in validation.values())
    for cfg in PROTOCOL["configurations"]:
        key = cfg["model"]
        fits = list(steps.get(key, {}).values())
        if key in ("deepsub_scratch", "deepsub_imagenet", "scratch"):
            assert len(fits) == 3 and set(fits) <= {1000, 2500, 5000}
        else:
            assert (
                fits
                == {
                    "pretrained": [0],
                    "adapted": [1000],
                    "standard_tf": [1000],
                    "same_time": [1500],
                    "aligned": [1500],
                    "offset_2d": [],
                }[key]
            )
    rows = read("shared_readout_counts.csv")
    pairs = {}
    for key in ("same_time", "aligned"):
        group = [r for r in rows if r["model"] == key and r["readout"] == "interval"]
        pairs[key] = {r["record"]: (int(r["weak_P_hit10"]), int(r["weak_P_n"])) for r in group}
        assert len(pairs[key]) == len(group) == 114
    control, aligned = pairs["same_time"], pairs["aligned"]
    assert control.keys() == aligned.keys()
    assert all(control[r][1] == aligned[r][1] for r in control)
    hits, n = np.sum(list(control.values()), axis=0)
    new_hits = sum(v[0] for v in aligned.values())
    assert (hits, new_hits, n) == (21765, 22619, 53585)
    change = 100 * (new_hits - hits) / n
    assert round(change, 2) == 1.59
    print(
        f"Weak P within ±0.1 s, interval peak selection: {hits} to {new_hits} of {n} (+{change:.2f} pp)."
    )


if __name__ == "__main__":
    check_windows()
    check_groups()
    check_budget_and_contrast()
