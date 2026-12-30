"""Recompute the paired comparisons from archived per-record counts."""

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
MODELS = ("CNN", "ALIGNED", "CNN_EPISODE_APEX", "EPISODE_APEX")
P, S, WEAK, ALL, F1, U, FULL = (
    "weak_P_R10",
    "weak_S_R10",
    "weak_R10",
    "overall_R50",
    "known_F1_R50",
    "known_unmatched",
    "all_F1_R50",
)


def rows(name):
    with (DATA / name).open(newline="") as source:
        return list(csv.DictReader(source))


def verify(recordings, result):
    cols = result["columns"]
    by_scope = defaultdict(lambda: np.zeros(len(cols), dtype=np.int64))
    seen = set()
    sources = set()
    rec_ids = set()
    for r in recordings:
        seed, model, rec = int(r["seed"]), r["method"], r["record"]
        key = (seed, model, rec)
        assert key not in seen
        seen.add(key)
        sources.add(r["source"])
        rec_ids.add(rec)
        counts = np.array([int(r[k]) for k in cols])
        for scope in ("all", r["cable"]):
            by_scope[scope, seed, model] += counts
    assert (len(rec_ids), len(sources), len(seen)) == (72, 44, 72 * 4 * 3)
    for scope, values in result["scope"].items():
        for i, seed in enumerate(result["seeds"]):
            for j, model in enumerate(MODELS):
                summed = by_scope[scope, seed, model]
                np.testing.assert_array_equal(summed, values["counts"][i][j])
                x = dict(zip(cols, summed))
                tp = x["tp50"]
                n = x["gt"]
                expected = {
                    P: x["weak_P_hit"] / x["weak_P_gt"],
                    S: x["weak_S_hit"] / x["weak_S_gt"],
                    WEAK: x["weak_hit"] / x["weak_gt"],
                    ALL: tp / n,
                    U: x["known_unmatched"],
                    F1: 2 * tp / (n + tp + x[U]),
                    FULL: 2 * tp / (n + tp + x["all_unmatched"]),
                    "all_unmatched": x["all_unmatched"],
                    "prefix": x["prefix"],
                }
                np.testing.assert_allclose(
                    [expected[k] for k in result["metrics"]],
                    values["rates"][i][j],
                    rtol=1e-13,
                    atol=1e-14,
                )
    design = {r["record_identifier"]: (r["source_id"], r["split"]) for r in rows("recordings.csv")}
    assert all(design[r["record"]] == (r["source"], "dev") for r in recordings)
    assert len({v[0] for v in design.values()}) == 384
    assert len(design) == 600
    for source in set(v[0] for v in design.values()):
        assert len({split for s, split in design.values() if s == source}) == 1


HIST_MODELS = (
    "deepsub_scratch",
    "deepsub_imagenet",
    "scratch",
    "pretrained",
    "standard_tf",
    "adapted",
    "same_time",
    "aligned",
    "dual",
)


def build(source):
    from historical import recall_summary, reporting_summary

    source.mkdir(parents=True, exist_ok=True)
    result = json.loads((DATA / "factorial_development.json").read_text())
    assert tuple(result["arms"]) == MODELS
    from paired_uncertainty import verify_intervals

    recordings = rows("development_record_counts.csv")
    verify(recordings, result)
    verify_intervals(recordings, result)
    for actual, saved in zip(reporting_summary(), rows("historical_reporting.csv"), strict=True):
        assert actual["model"] == saved["model"]
        for k, v in actual.items():
            if k != "model":
                np.testing.assert_allclose(v, float(saved[k]), atol=1e-10, rtol=1e-11)
    historic = list(recall_summary())
    for row, check in zip(historic, rows("historical_summary.csv"), strict=True):
        assert (row["group"], row["tolerance_s"]) == (check["group"], float(check["tolerance_s"]))
        for k in (
            *HIST_MODELS,
            "adapted_hits",
            "aligned_hits",
            "dual_hits",
            "difference_pp",
            "low_pp",
            "high_pp",
            "readout_pp",
            "readout_low_pp",
            "readout_high_pp",
        ):
            np.testing.assert_allclose(row[k], float(check[k]), atol=1e-10, rtol=1e-11)
    from common_summary import MODELS as encoders, load_rows, summarize

    shared = summarize(load_rows(DATA / "shared_readout_counts.csv"), load_rows(DATA / "recordings.csv"))
    archived = json.loads((DATA / "shared_readout_summary.json").read_text())
    # Check the Table 1 renderer inputs against the per-record counts.
    rendered_inputs = rows("shared_readout_metrics.csv")
    assert len(rendered_inputs) == 2 * len(encoders)
    assert {(r["model"], r["readout"]) for r in rendered_inputs} == {
        (m, rule) for m in encoders for rule in ("local", "interval")
    }
    for r in rendered_inputs:
        fit = shared["models"][r["model"]]
        assert len(fit["fits"]) == int(r["fits"])
        for metric, value in fit[r["readout"]].items():
            np.testing.assert_allclose(value, float(r[metric]), rtol=1e-11, atol=1e-10)
    for m in encoders:
        for ro in ("local", "interval", "interval_minus_local"):
            for metric, v in shared["models"][m][ro].items():
                np.testing.assert_allclose(v, archived["models"][m][ro][metric], rtol=1e-11, atol=1e-10)
    for comparator, metrics in shared["full_minus_comparator_under_interval"].items():
        for metric, triple in metrics.items():
            reference = archived["full_minus_comparator_under_interval"][comparator][metric]
            np.testing.assert_allclose(triple, reference, rtol=1e-11, atol=1e-10)
    combined = shared["complete_minus_adapted_local"]
    for key, expected in (("labelled_F1", [1.89, 1.13, 2.78]), ("weak_P_R10", [0.42, -1.36, 2.12])):
        np.testing.assert_array_equal(np.round(combined[key], 2), expected)
    (source / "paired_summary.json").write_text(json.dumps(shared, indent=2, allow_nan=False) + "\n")
    print("Verified paired interval-rule contrasts and the comparison with the local-maxima backbone.")
    print("Verified 864 validation rows, 3,192 test counts and paired confidence intervals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
