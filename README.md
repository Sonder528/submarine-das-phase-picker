# Submarine DAS phase picking

Code, fitted models and evaluation data for *Centre-Anchored Temporal Sampling and Interval Peak Selection for Weak Seismic Arrivals on Submarine Fibre*.

**Use [v1.1.0](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.1.0) for the five-figure manuscript.** The repository includes the measurements for Figures 1–5 and S1–S2, the counts behind Tables 1–3 and S1–S10, and a CPU inference example. The four fitted states are unchanged and remain on [v1.0.0](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.0.0). That older source tree has a previous set of figures.

## Rebuild the paper figures and tables

Start in an empty folder with Git and Python 3.12 on macOS or Linux. This step needs no GPU, model weights, LaTeX installation or full waveform files. For the fixed snapshot, download and extract the [v1.1.0 ZIP](https://github.com/Sonder528/submarine-das-phase-picker/archive/refs/tags/v1.1.0.zip) and start at the virtual environment command inside the extracted folder.

~~~sh
git clone https://github.com/Sonder528/submarine-das-phase-picker.git
cd submarine-das-phase-picker
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements_plots.txt
python make_article.py --all
~~~

Open **`build/figures/Fig1.pdf`** first. All five main and two supplementary figures are exported as PDF, SVG and PNG. The command also writes the three main tables and Table S7 to `build/tables/`, the other supplementary tables to `build/supplement/`, and 17 CSV files to `build/values/`.

A successful run ends in `PASS`. The program checks the 37 evaluation files against Supplement S2, runs the numerical checks and compares the regenerated files with the article sources. On the reference platform the last comparison reads

~~~text
figures: 7/7 byte-identical to reference.
values: 17/17 byte-identical to reference.
tables: 13/13 byte-identical to reference.
~~~

Exact file comparisons are recorded in `build/comparison.json`. Rendering libraries, line endings and floating-point implementations can affect bytes across platforms. Numerical failures stop the run. Use `python make_article.py --all --strict` to stop on any byte difference as well. Add `--pdf-only` to skip SVG and PNG.

## What each figure shows

| Figure | Input | Result to look for |
| --- | --- | --- |
| 1 | Weak P arrivals, test earthquake 11731031 | Within the 600-channel section, 155 backbone picks and 286 aligned picks match within ±100 ms. |
| 2 | PhaseNet-DAS architecture and training record 11707188 | The E2 sampler feeds E3 and the D2 skip connection. The P and S picks on channel 3805 are at 9.03 and 16.80 s. |
| 3 | Fixed weak P probabilities, validation earthquake 11707305 | Interval selection reduces 19 picks to 13 on channels 7288–7300. All 13 matched arrivals are retained. |
| 4 | Paired test results by earthquake, both models using interval peaks | Weak P recall rises for 12 of 14 contributing earthquakes and weak S recall for 17 of 34. Pooled changes are +1.90 and +0.81 percentage points. |
| 5 | Selected weak S sections, test earthquake 11732373 | Matches rise from 132 to 162 of 207 on KKFLS and 82 to 117 of 143 on TERRA. These selected sections illustrate the effect on two cables. |
| S1, S2 | E2 feature reads and interval boundaries | Measured sampling weights, a measured S response and the synthetic 10- versus 11-sample gap checks. |

## Run the released models on CPU

Continue in the activated environment. This installs PyTorch and h5py, downloads four states (163.3 MiB total) and verifies their sizes and SHA-256 digests against [weights.json](weights.json).

~~~sh
python -m pip install -r requirements_model.txt
python fetch_weights.py all
python make_article.py --model
python example_record.py build/crop.npz
~~~

The check loads the adapted backbone and the aligned model from each installed state. It also replays the training example behind Figures 2 and S1. The HDF5 demonstration uses a separate validation crop from 11710846. It produces two catalogues of 177 local and 138 interval peaks in the reference environment. Choose a new output filename if you repeat the last command.

## Scope of reproduction

The paper evaluates two changes to PhaseNet-DAS. A four-head sampler learns when to read four neighbouring E2 columns while the centre stays fixed. This adds 9,961 parameters. The readout retains one native peak per interval above a strict float32 threshold of 0.30, bridges at most 10 inactive samples and selects the earliest sample in an exact tie.

The quick start reproduces the figures, aggregated metrics, comparisons and uncertainty estimates from released measurements and counts. The model commands run inference on included inputs. **Training all configurations and recomputing every catalogue from the full MLSubDAS waveforms are outside this release.** The test set has been evaluated previously. See the [reproduction guide](REPRODUCING.md) for the split definitions, table provenance, controls, original-record inference and environment notes.

[Data dictionary](evaluation/DATA_DICTIONARY.txt) · [Model and fitting protocol](picker/MODEL_GUIDE.txt) · [Code licence](LICENSE) · [Third-party licences and data attribution](THIRD_PARTY.md)

The authors' original code is MIT-licensed. The PhaseNet-DAS backbone retains the [EQNet licence](picker/backbone/LICENSE). Credit [Xiao et al.](https://doi.org/10.1093/gji/ggag061) for the [MLSubDAS data](https://seisbench.readthedocs.io/en/stable/pages/documentation/data/das_datasets.html#mlsubdas) and [Zhu et al.](https://doi.org/10.1038/s41467-023-43355-3) for PhaseNet-DAS.
