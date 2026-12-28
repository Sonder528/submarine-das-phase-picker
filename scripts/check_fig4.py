"""Check the two Fig. 4 pooled intervals with the original paired earthquake bootstrap."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "evaluation/data"


def rows(file):
    with (D / file).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    roster = {
        r["record_identifier"]: r["source_id"]
        for r in rows("recordings.csv")
        if r["split"] == "test"
    }
    universe = sorted(set(roster.values()))
    assert len(universe) == 72 and len(roster) == 114
    result = json.loads((D / "shared_readout_summary.json").read_text())
    plan = result["bootstrap"]
    assert (plan["unit"], plan["draws"], plan["seed"]) == ("earthquake", 10000, 20261127)
    counts = rows("shared_readout_counts.csv")
    models = ["adapted", "aligned"]
    rec = {
        (r["record"], r["model"]): r
        for r in counts
        if r["model"] in models and r["readout"] == "interval"
    }
    assert len(rec) == 2 * len(roster)
    indices = {s: i for i, s in enumerate(universe)}
    # Draw all 72 earthquakes with replacement. Both cables and both models travel together.
    weights = np.random.default_rng(plan["seed"]).multinomial(
        72, np.full(72, 1 / 72), size=plan["draws"]
    )
    for ph in ["P", "S"]:
        sums = np.zeros((72, 3), dtype=np.int64)
        for record, s in roster.items():
            a, b = [rec[record, m] for m in models]
            assert a["source"] == b["source"] == s
            n = f"weak_{ph}_n"
            h = f"weak_{ph}_hit10"
            assert a[n] == b[n]
            sums[indices[s]] += np.array([int(a[h]), int(b[h]), int(a[n])])
        bb, al, den = (weights @ sums).T
        ok = den > 0
        values = 100 * al[ok] / den[ok] - 100 * bb[ok] / den[ok]
        obs = 100 * (sums[:, 1].sum() - sums[:, 0].sum()) / sums[:, 2].sum()
        estimates = np.r_[obs, np.quantile(values, [0.025, 0.975])]
        ref = result["full_minus_comparator_under_interval"]["adapted"][f"weak_{ph}_R10"]
        np.testing.assert_allclose(estimates, ref, atol=3e-11, rtol=1e-12)
        print(
            "Weak",
            ph,
            "contributors",
            int((sums[:, 2] > 0).sum()),
            "valid draws",
            int(ok.sum()),
            "pooled delta and percentile interval in pp",
            estimates,
        )
    print("PASS: Both paired bootstrap intervals reproduce the archived values.")


if __name__ == "__main__":
    verify()
