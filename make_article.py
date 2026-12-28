"""Verify the archived results and rebuild the five main and two supplementary figures."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from evaluation.check_outputs import check_inputs, check_outputs
from scripts.table3 import paired_changes

HERE = Path(__file__).resolve().parent
DATA = HERE / "evaluation" / "data"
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
TABLE1_COLS = ["weak_P_R10", "labelled_F1", "weak_S_R10", "all_R10", "all_R50", "full_F1"]
TABLES7_COLS = [
    "all_R10", "all_R50", "weak_R10", "weak_R50",
    "weak_P_R10", "weak_P_R50", "weak_S_R10", "weak_S_R50",
]
TABLE2_COLS = [
    "weak_R10", "weak_P_R10", "weak_S_R10",
    "overall_R50", "known_F1_R50", "known_unmatched",
]


def formatted_rows(matrix, formats, smaller=()):
    values = [[format(v, f) for f, v in zip(formats, row, strict=True)] for row in matrix]
    best = [
        (min if k in smaller else max)(float(row[k].replace(",", "")) for row in values)
        for k in range(len(formats))
    ]
    return [
        [r"\textbf{" + cell + "}" if float(cell.replace(",", "")) == best[k] else cell
         for k, cell in enumerate(row)]
        for row in values
    ]


def write_table(path, header, labels, cells, breaks=None):
    rows = [" & ".join(label + row) + r" \\" for label, row in zip(labels, cells, strict=True)]
    for i, command in (breaks or {}).items():
        rows[i] = command + "\n" + rows[i]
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
            r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
& \multicolumn{2}{c}{Primary measures (\%)} & \multicolumn{3}{c}{Other recall (\%)} & Full output (\%) \\
\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-7}
& Weak P recall & Labelled F1 & Weak S & All & All & Full F1 \\
Model configuration & $\pm 0.1$~s & $\pm 0.5$~s & $\pm 0.1$~s & $\pm 0.1$~s & $\pm 0.5$~s & $\pm 0.5$~s \\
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
        cells = formatted_rows(matrix, [".2f"] * len(columns))
        row_labels = [label.copy() for label in labels]
        breaks = {}
        if columns == TABLE1_COLS:
            breaks = {4: r"\midrule", 8: r"\midrule"}
            for label, row in zip(row_labels, interval_rows, strict=True):
                if int(row["fits"]) == 3:
                    label[0] += r"$^{\dagger}$"
            summary = json.loads((DATA / "shared_readout_summary.json").read_text())
            comparisons = summary["full_minus_comparator_under_interval"]
            for model, label in (("adapted", "Adapted backbone"), ("same_time", "Same-time attention")):
                row_labels.append([r"$\Delta$ vs.\ " + label + " (pp)"])
                diffs = []
                for metric in columns:
                    change, low, high = comparisons[model][metric]
                    star = "^{*}" if low * high > 0 else ""
                    diffs.append("$" + f"{change:+.2f}{star}" + "$")
                cells.append(diffs)
        write_table(tables_dir / filename, header, row_labels, cells, breaks)

    exp = json.loads((DATA / "factorial_development.json").read_text(encoding="utf-8"))
    rates = np.asarray(exp["scope"]["all"]["rates"]).mean(axis=0)
    rows = [
        [row[exp["metrics"].index(k)] * (1 if k == "known_unmatched" else 100) for k in TABLE2_COLS]
        for row in rates
    ]
    assert exp["arms"] == ["CNN", "ALIGNED", "CNN_EPISODE_APEX", "EPISODE_APEX"]
    labels2 = [["Off", "Off"], ["On", "Off"], ["Off", "On"], ["On", "On"]]
    header2 = r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcccccc@{}}
\toprule
\multicolumn{2}{c}{Components} & \multicolumn{3}{c}{Weak recall, $\pm 0.1$~s (\%)} & \multicolumn{3}{c}{All phases, $\pm 0.5$~s} \\
\cmidrule(lr){1-2} \cmidrule(lr){3-5} \cmidrule(lr){6-8}
Temporal sampling & Interval peaks & P+S & P & S & Recall (\%) & Labelled F1 (\%) & Unmatched \\
\midrule"""
    cells = formatted_rows(rows, [".2f"] * 5 + [",.0f"], {5})
    for row in cells:
        row[-1] = row[-1].replace(",", r"\,")
    contrast = exp["contrasts"]["EPISODE_APEX vs CNN"]
    delta = []
    for key in TABLE2_COLS:
        count = key == "known_unmatched"
        item = contrast["marked_reduction" if count else key]
        star = "^{*}" if np.prod(item["ci95"]) > 0 else ""
        change = float(item["mean"]) * 100
        value = f"{-change:+.1f}" + r"\%" if count else f"{change:+.2f}"
        delta.append("$" + value + star + "$")
    cells.append(delta)
    labels2.append([r"\multicolumn{2}{@{}l}{$\Delta$ Both On vs.\ Both Off}"])
    write_table(tables_dir / "table2_validation_ablation.tex", header2, labels2, cells, {4: r"\midrule"})
    paired = paired_changes()
    write_table(
        tables_dir / "table3_paired_fits.tex",
        r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
Weak phase & Peak rule & Fit 1 & Fit 2 & Fit 3 & Mean \\
\midrule""",
        [[p if i % 2 == 0 else "", rule] for i, (p, rule, *_) in enumerate(paired)],
        [["$" + f"{v:+.2f}" + "$" for v in values] for _, _, *values in paired],
        {2: r"\addlinespace[3pt]", 4: r"\addlinespace[3pt]"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "build",
                        help="Output folder, default: build/ in the repository.")
    parser.add_argument("--all", action="store_true",
                        help="Also run paired analyses and render all five main and two supplementary figures.")
    parser.add_argument("--strict", action="store_true",
                        help="Require byte-identical PDFs, LaTeX tables and CSV exports. Use with --all.")
    parser.add_argument("--pdf-only", action="store_true",
                        help="Skip SVG and PNG formats. Use with --all.")
    parser.add_argument("--model", action="store_true",
                        help="Also run the CPU model checks. Install the full requirements and fetch weights first.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE to keep numerical checks active.")
    if (args.strict or args.pdf_only) and not args.all:
        parser.error("--strict and --pdf-only require --all")
    if args.model and not (HERE / "picker/aligned_state.pt").is_file():
        parser.error("Run python fetch_weights.py historical before --model.")
    out = args.output.resolve()
    if out == HERE or out == DATA or DATA in out.parents:
        parser.error("Choose a dedicated output folder outside the input archives.")
    env = os.environ.copy()
    env.pop("QA", None)
    env.update(PYTHONUTF8="1", FIG_LANG="en", FIG2_LAYOUT="horizontal",
               PLOT_OUTPUT=str(out / "figures"), FIG_FORMATS="pdf" if args.pdf_only else "pdf,svg,png")

    def run(path, *arguments):
        print(f"\n> {path}", flush=True)
        subprocess.run([sys.executable, str(HERE / path), *map(str, arguments)],
                       check=True, cwd=HERE, env=env)

    check_inputs()
    run("evaluation/test_readout_edges.py")
    run("evaluation/verify_tables.py")
    run("scripts/verify_s3.py")
    with (DATA / "shared_readout_metrics.csv").open(newline="", encoding="utf-8") as f:
        scores = {(r["model"], r["readout"]): r for r in csv.DictReader(f)}
    assert len(scores) == 2 * len(ENCODERS)
    make_tables(out / "tables", scores)
    if args.all:
        run("evaluation/make_tables.py", "--source", out / "checks", "--supplement", out / "supplement")
        run("evaluation/source_effects.py", "--out", out / "supplement")
        run("evaluation/protocol_tables.py", out / "supplement")
        with (out / "supplement/source_readout_counts.csv").open(newline="") as actual:
            with (HERE / "evaluation/source_readout_counts.csv").open(newline="") as expected:
                if list(csv.reader(actual)) != list(csv.reader(expected)):
                    raise ValueError("Validation counts differ from the archived earthquake totals.")
        run("scripts/check_fig4.py")
        run("scripts/check_fig5.py")
        run("redraw.py")
        run("export_values.py", out / "values")
        check_outputs(out, args.strict)
    if args.model:
        run("evaluation/check_states.py")
        run("scripts/check_parameters.py")
        run("scripts/check_fig3.py")
        run("scripts/check_figure_trace.py")
        run("evaluation/measure_reads.py", HERE / "picker")
        run("evaluation/verify_feature_query.py", HERE / "picker")
    print(f"\nPASS: requested numerical checks completed. Output: {out}")


if __name__ == "__main__":
    main()
