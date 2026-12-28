"""Make Tables S8-S10 from the roster, fit records, protocol metadata and counts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from verify_tables import verify_interval_rules

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SPLITS = ("train", "dev", "test")
RULE = r"\midrule"


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def tex_row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def write(folder, name, columns, rows):
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + "@{}}",
             r"\toprule", *rows, r"\bottomrule", r"\end{tabular*}"]
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def thousands(n):
    return f"{n:,}".replace(",", r"\,") if n >= 10000 else f"{n:,}"


def weak_counts(rows, column):
    # The reference count on a recording is shared across models, fits and readouts.
    count = {}
    for r in rows:
        key = r["source"], r["record"]
        n = int(r[column])
        assert count.setdefault(key, n) == n
    return sum(count.values()), len({s for (s, _), n in count.items() if n > 0})


def splits(folder):
    roster = read("recordings.csv")
    training = {r["record_identifier"]: r for r in roster if r["split"] == "train"}
    contrast = read("weak_training_contrast.csv")
    assert {r["record"] for r in contrast} == set(training)
    assert {int(r["channels"]) for r in roster} == {8530, 8531}
    assert all(int(r["samples"]) == 12000 and float(r["sampling_rate_hz"]) == 100 for r in roster)

    def counts(label, fn):
        v = [fn([r for r in roster if r["split"] == sp]) for sp in SPLITS]
        return tex_row(label, *v, sum(v))

    rows = [tex_row("Quantity", "Train", "Validation", "Test", "Total"), RULE,
            counts("Earthquakes", lambda rs: len({r["source_id"] for r in rs})),
            counts("Two-minute recordings (8,530--8,531 ch., 100~Hz)", len)]
    for phase in "PS":
        rows.append(counts(f"Recordings with released {phase} reference",
                           lambda rs: sum(int(r[phase + "_labels"]) > 0 for r in rs)))
    rows.append(RULE)
    for phase in "PS":
        group = [r for r in contrast if r["curve"].startswith(phase + "_") and r["contrast_db"]]
        cut = np.quantile([float(r["contrast_db"]) for r in group], 1/3)
        # Some S records include two curves. The roster only gives per-record totals.
        # Use archived training reference totals, never count a record twice.
        archived = PROTOCOL["training_references"]
        assert sum(int(r[phase + "_labels"]) for r in training.values()) == archived["all_" + phase]
        train = archived["weak_" + phase]
        if phase == "P":
            assert len({r["record"] for r in group}) == len(group)
            assert sum(int(training[r["record"]]["P_labels"]) for r in group
                       if float(r["contrast_db"]) <= cut) == train
        dev, nd = weak_counts(read("development_record_counts.csv"), f"weak_{phase}_gt")
        test, nt = weak_counts(read("shared_readout_counts.csv"), f"weak_{phase}_n")
        rows.append(tex_row(fr"Weak {phase} arrival references ($\le {cut:+.3f}$~dB)",
                            thousands(train), f"{thousands(dev)} ({nd} eq)",
                            f"{thousands(test)} ({nt} eq)", thousands(train + dev + test)))
    write(folder, "tableS8_splits.tex", "lrrrr", rows)


def models(folder):
    # Input transforms, initialization and training budgets are protocol metadata.
    steps = defaultdict(dict)
    for r in read("shared_readout_fits.csv"):
        steps[r["model"]][r["fit"]] = int(r["step"])
    validation = defaultdict(set)
    for r in read("s3_fit_counts.csv"):
        validation[r["method"]].add(r["seed"])
    assert sum(map(len, steps.values())) == 14
    assert len(validation) == 4 and all(len(v) == 3 for v in validation.values())
    rows = [tex_row("Configuration", "Init.", r"Input / crop ($T \times X$)",
                    "Training / selection", "Inference", "Fits (T/V)"), RULE]
    for cfg in PROTOCOL["configurations"]:
        key = cfg["model"]
        if key == "adapted":
            rows.append(RULE)
        fit_steps = list(steps.get(key, {}).values())
        if key in ("deepsub_scratch", "deepsub_imagenet", "scratch"):
            assert len(fit_steps) == 3 and set(fit_steps) <= {1000, 2500, 5000}
        else:
            assert fit_steps == {"pretrained": [0], "adapted": [1000], "standard_tf": [1000],
                                 "same_time": [1500], "aligned": [1500], "offset_2d": []}[key]
        dev = validation.get(cfg["validation_method"], set())
        fits = f"{len(fit_steps) or '---'} / {len(dev) or '---'}"
        rows.append(tex_row(cfg["name"], cfg["initialization"], cfg["input"], cfg["selection"],
                            cfg["inference"], fits))
    write(folder, "tableS9_models.tex", "llllll", rows)


def selection(folder):
    rows = [tex_row("", r"\multicolumn{2}{c}{Weak P+S, $\pm 0.1$~s}",
                    r"\multicolumn{2}{c}{Labelled F1, $\pm 0.5$~s}",
                    r"\multicolumn{2}{c}{Labelled unmatched}").lstrip(),
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
            tex_row("Candidate readout rule", r"Recall (\%)", r"$\Delta$ (pp)",
                    r"F1 (\%)", r"$\Delta$ (pp)", "Count / fit", r"Drop (\%)"), RULE]
    labels = {"ALIGNED": "Local maxima (21-sample control)",
              "EPISODE_APEX": r"\textbf{Highest native peak (selected)}",
              "CHANGE_BOUNDARY": "Learned interval change-point",
              "LOCAL_BOUNDARY": "Learned local boundary"}

    def signed(x):
        return ("$-$" if x < 0 else "$+$") + f"{abs(x):.2f}"

    for rule, (r, dr, f, df, count, drop) in verify_interval_rules().items():
        baseline = rule == "ALIGNED"
        rows.append(tex_row(labels[rule], f"{r:.2f}", "---" if baseline else signed(dr),
                            f"{f:.2f}", "---" if baseline else signed(df), thousands(count),
                            "---" if baseline else f"{drop:.2f}"))
    write(folder, "tableS10_interval_rules.tex", "lcccccc", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    output = parser.parse_args().folder
    output.mkdir(parents=True, exist_ok=True)
    splits(output)
    models(output)
    selection(output)
    print("S8-S10: checked splits, fit records and readout rules. Training totals and settings use protocol.json.")
