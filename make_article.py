"""Verify all archived counts, run readout unit tests, and rebuild tables and all five figures."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "evaluation" / "data"
SCRIPTS = HERE / "scripts"
ENCODERS = [
    ("deepsub_scratch", "DeepSubDAS, scratch"),
    ("deepsub_imagenet", "DeepSubDAS, ImageNet"),
    ("scratch", "PhaseNet-DAS, scratch"),
    ("pretrained", "PhaseNet-DAS, released"),
    ("adapted", "Adapted backbone"),
    ("standard_tf", "Two-layer Transformer"),
    ("same_time", "Same-time attention"),
    ("aligned", "Centre-anchored alignment"),
]
TABLE1_COLS = ["weak_P_R10", "weak_S_R10", "all_R10", "all_R50", "labelled_F1", "full_F1"]
TABLES7_COLS = [
    "all_R10", "all_R50", "weak_R10", "weak_R50",
    "weak_P_R10", "weak_P_R50", "weak_S_R10", "weak_S_R50",
]
TABLE2_COLS = [
    "weak_R10", "weak_P_R10", "weak_S_R10",
    "overall_R50", "known_F1_R50", "known_unmatched",
]
FIGURE_SCRIPTS = [
    "plot_fig1_real_weakP.py",
    "plot_fig2_method_real.py",
    "plot_fig3_test_benchmark.py",
    "plot_fig4_ablation_controls.py",
    "plot_fig5_failure_diagnostic.py",
]


def formatted_rows(matrix, formats, smaller=()):
    values = [[format(v, f) for f, v in zip(formats, row)] for row in matrix]
    best = [
        (min if k in smaller else max)(float(row[k].replace(",", "")) for row in values)
        for k in range(len(formats))
    ]
    return [
        [r"\textbf{" + cell + "}" if float(cell.replace(",", "")) == best[k] else cell
         for k, cell in enumerate(row)]
        for row in values
    ]


def write_table(path, header, labels, cells):
    rows = [" & ".join(label + row) + r" \\" for label, row in zip(labels, cells)]
    path.write_text(
        header + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular*}" + "\n",
        encoding="utf-8",
    )


def make_tables(tables_dir, scores):
    tables_dir.mkdir(parents=True, exist_ok=True)
    interval_rows = [scores[key, "interval"] for key, _ in ENCODERS]
    labels = [
        ["Complete picker (aligned E2)" if key == "aligned" else name]
        for key, name in ENCODERS
    ]
    for filename, columns, header in [
        (
            "table1_test_benchmark.tex",
            TABLE1_COLS,
            r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Recall, $\pm0.1$ s} & \multicolumn{3}{c@{}}{$\pm0.5$ s} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Encoder & Weak P & Weak S & All & All recall & Labelled F1 & Full F1 \\
\midrule""",
        ),
        (
            "tableS7_all_recall.tex",
            TABLES7_COLS,
            r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{All} & \multicolumn{2}{c}{Weak P+S} & \multicolumn{2}{c}{Weak P} & \multicolumn{2}{c@{}}{Weak S} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Encoder & 0.1 s & 0.5 s & 0.1 s & 0.5 s & 0.1 s & 0.5 s & 0.1 s & 0.5 s \\
\midrule""",
        ),
    ]:
        matrix = [[float(row[k]) for k in columns] for row in interval_rows]
        write_table(tables_dir / filename, header, labels, formatted_rows(matrix, [".2f"] * len(columns)))

    exp = json.loads((DATA / "factorial_development.json").read_text(encoding="utf-8"))
    rates = np.asarray(exp["scope"]["all"]["rates"]).mean(axis=0)
    rows = [
        [row[exp["metrics"].index(k)] * (1 if k == "known_unmatched" else 100) for k in TABLE2_COLS]
        for row in rates
    ]
    assert exp["arms"] == ["CNN", "ALIGNED", "CNN_EPISODE_APEX", "EPISODE_APEX"]
    labels2 = [["Off", "Local"], ["On", "Local"], ["Off", "Interval"], ["On", "Interval"]]
    header2 = r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{Weak recall, $\pm0.1$ s} & \multicolumn{3}{c@{}}{All phases, $\pm0.5$ s} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Alignment & Peaks & P+S & P & S & Recall & Labelled F1 & Unmatched \\
\midrule"""
    write_table(
        tables_dir / "table2_validation_ablation.tex",
        header2,
        labels2,
        formatted_rows(rows, [".2f"] * 5 + [",.0f"], {5}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "build",
        help="Output directory for generated tables/, supplement/, and figures/.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run unit tests, verify all per-record counts and bootstraps, and rebuild all five figures and supporting tables.",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    evaluate = HERE / "evaluation"

    def run(path, *arguments):
        subprocess.run([sys.executable, str(path), *map(str, arguments)], check=True)

    run(evaluate / "test_readout_edges.py")
    run(evaluate / "verify_tables.py")

    with (DATA / "shared_readout_metrics.csv").open(newline="", encoding="utf-8") as stream:
        scores = {(r["model"], r["readout"]): r for r in csv.DictReader(stream)}
    assert len(scores) == 2 * len(ENCODERS)
    make_tables(out / "tables", scores)

    if args.all:
        run(evaluate / "make_tables.py", "--source", out / "checks", "--supplement", out / "supplement")
        run(evaluate / "source_effects.py", "--out", out / "supplement")
        with (out / "supplement" / "source_readout_counts.csv").open(newline="", encoding="utf-8") as actual:
            with (evaluate / "source_readout_counts.csv").open(newline="", encoding="utf-8") as expected:
                if list(csv.reader(actual)) != list(csv.reader(expected)):
                    raise ValueError("Figure 4 source contributions differ from the archived counts.")
        fig_dir = out / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for script in FIGURE_SCRIPTS:
            run(SCRIPTS / script, "--out-dir", fig_dir)

    print(f"All requested verification steps and outputs completed under {out}")


if __name__ == "__main__":
    main()
