"""Check the sampling controls from independent per-fit aggregate counts at fixed local maxima."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "data"


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def scores(row):
    h, p, s = (int(row[k]) for k in ("weak_hit", "weak_P_hit", "weak_S_hit"))
    n, np, ns = (int(row[k]) for k in ("weak_gt", "weak_P_gt", "weak_S_gt"))
    m, g, u, v = (int(row[k]) for k in ("tp50", "gt", "known_unmatched", "all_unmatched"))
    assert (h, n) == (p + s, np + ns) and (np, ns, g) == (14089, 18748, 304579)
    return h / n, p / np, s / ns, m / g, 2 * m / (m + g + u), u, 2 * m / (m + g + v)


def main():
    models = ["CNN", "SAME_TIME", "LOCAL_DEFORMABLE_2D", "ALIGNED"]
    metrics = [
        "weak_R10",
        "weak_P_R10",
        "weak_S_R10",
        "overall_R50",
        "known_F1_R50",
        "known_unmatched",
        "all_F1_R50",
    ]
    data = read("sampling_fit_counts.csv")
    summary = {r["model"]: r for r in read("development_means.csv") if r["scope"] == "ALL"}
    weak = read("sampling_control_counts.csv")
    dev = read("development_record_counts.csv")
    assert len(data) == 12
    for method in models:
        group = [r for r in data if r["method"] == method]
        assert sorted(r["seed"] for r in group) == ["20261107", "20261108", "20261109"]
        for row in group:
            subset = [
                x
                for x in (dev if method in ("CNN", "ALIGNED") else weak)
                if x["seed"] == row["seed"] and x["method"] == method
            ]
            assert len(subset) == 72
            if method in ("CNN", "ALIGNED"):
                pairs = [(k, k) for k in row if k not in ("method", "seed")]
            else:
                pairs = [
                    ("weak_P_hit", "P_tp10"),
                    ("weak_P_gt", "P_gt"),
                    ("weak_S_hit", "S_tp10"),
                    ("weak_S_gt", "S_gt"),
                ]
            for k, source in pairs:
                assert int(row[k]) == sum(int(x[source]) for x in subset), (method, k)
        rates = [mean(items) for items in zip(*(scores(x) for x in group))]
        for k, value in zip(metrics, rates):
            assert abs(value - float(summary[method][k])) < 1.0e-9, (method, k)
        print(method, " ".join(f"{v:.0f}" if i == 5 else f"{100 * v:.2f}" for i, v in enumerate(rates)))
    print("Sampling controls verified from twelve sets of counts (four models, three paired fits).")


if __name__ == "__main__":
    main()
