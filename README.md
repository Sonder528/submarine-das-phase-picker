# Submarine DAS phase picking

Code, fitted models and evaluation data for *Centre-Anchored Temporal Sampling and Interval Peak Selection for Picking Weak Seismic Arrivals on Submarine Fibre*.

[Release v1.2.0 and weights](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.2.0) · [Evaluation data](evaluation/data) · [Figure 2 and equations](METHODS.md) · [Reproduction guide](REPRODUCING.md)

The picker estimates P and S arrival times on individual fibre channels. It extends PhaseNet-DAS in two ways.

- **Centre-anchored temporal sampling** fixes the query time. Four attention heads learn when to read each neighbouring column in the second encoder stage.
- **Interval peak selection** bridges brief gaps in the probability trace and returns the time of maximum probability in each interval.

## Reproduce the paper

Use Python 3.12 on macOS or Linux. The figure and table checks run on CPU using archived measurements. They require neither fitted weights nor the full waveform collection.

~~~sh
git clone --branch v1.2.0 --depth 1 https://github.com/Sonder528/submarine-das-phase-picker.git
cd submarine-das-phase-picker
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements_plots.txt
python make_article.py --all
~~~

A successful run ends in `PASS`. The command verifies 34 evaluation inputs, recomputes the paired earthquake comparisons and writes the following results.

| Output | Contents |
| --- | --- |
| `build/figures/` | Figures 1–5 in PDF, SVG and PNG |
| `build/tables/` | Tables 1–3 as LaTeX tabular environments |
| `build/values/` | 17 CSV files with plotted values, intermediate calculations and interval checks |
| `build/checks/` | Recomputed paired estimates and earthquake counts |
| `build/comparison.json` | SHA-256 comparisons with English manuscript assets and reference CSV files |

Numerical failures stop the run. Add `--strict` to require identical file hashes in the [reference environment](REPRODUCING.md). Other rendering libraries and platforms can produce byte differences. Add `--pdf-only` to skip PNG and SVG.

## Run the models

Each of the [four fitted states](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.2.0) contains the temporal sampling layer and its matching frozen backbone. Continue in the same environment.

~~~sh
python -m pip install -r requirements_model.txt
python fetch_weights.py all
python make_article.py --all --model --pdf-only
python example_record.py build/crop.npz
~~~

The downloader checks file sizes and SHA-256 digests against [weights.json](weights.json). The CPU checks load both variants of each state, trace the Figure 2 example and verify the interval decisions in Figure 3. The final command runs a separate validation crop through the HDF5 inference interface. Use a new output path for a repeat run.

## Read the comparisons

The 114 test recordings contain 53,585 weak P reference arrivals from 14 earthquakes. These results use interval peak selection at threshold 0.30 and a ±0.1 s matching tolerance.

| Model | Matched weak P arrivals | Recall |
| --- | ---: | ---: |
| Adapted backbone | 21,600 | 40.31% |
| Same-time attention | 21,765 | 40.62% |
| Centre-anchored temporal sampling | 22,619 | 42.21% |

At equal parameter count and training budget, temporal sampling recovered **854 additional arrivals** compared with same-time attention, a gain of **1.59 percentage points**. Figure 4 compares temporal sampling with the adapted backbone, a gain of 1.90 points.

For the same aligned probability traces, switching from local to interval peak selection reduced unmatched picks on phase-labelled channels from 24,761 to 16,540 at ±0.5 s. Labelled-channel F1 rose from 91.58% to 92.66%. The [reproduction guide](REPRODUCING.md) gives the other comparisons and confidence intervals.

## Scope and credit

This retrospective study uses Cook Inlet records from MLSubDAS chunks 00–05. The [data index](evaluation/data) links the original waveforms and labels to the study split and measured excerpts. The public files support inference, figure reconstruction and reanalysis of archived counts. Training code, weights for all external comparators and full waveforms are outside this release.

The original code is [MIT-licensed](LICENSE). The PhaseNet-DAS backbone retains the [EQNet licence](picker/backbone/LICENSE). Credit [Xiao et al.](https://doi.org/10.1093/gji/ggag061) for MLSubDAS and [Zhu et al.](https://doi.org/10.1038/s41467-023-43355-3) for PhaseNet-DAS. See [third-party terms](THIRD_PARTY.md) and the [fitting protocol](picker/MODEL_GUIDE.txt).
