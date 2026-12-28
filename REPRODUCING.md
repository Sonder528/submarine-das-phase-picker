# Reproducing the five-figure manuscript

Use [the README commands](README.md) from the repository root. For an exact code reference use the Git tag `v1.1.0`. Supplement S2 packages the same evaluation inputs and the same four fitted states in a different directory layout. This repository keeps one copy of each measurement under `evaluation/data/`. The `code/picker/` and `scripts/verify_tables.py` paths in the supplement correspond to `picker/` and `evaluation/verify_tables.py` here.

## Choosing a run

| Command after installation | Purpose |
| --- | --- |
| `python example_readout.py` | Reproduce the measured Fig. S2a peak at sample 2199, 21.99 s, probability 0.587. Only NumPy is needed. |
| `python make_article.py` | Check the inputs, readout edge cases, table statistics and splits. Write Tables 1–3 and S7. |
| `python make_article.py --all` | Add earthquake bootstraps, all supplementary tables, seven figures and 17 CSV files. |
| `python make_article.py --all --strict --pdf-only --output build/strict` | Require all PDF, LaTeX table and CSV hashes to match the paper export. |
| `python redraw.py 3 4 5` | Redraw individual figures into `figures/`. With no numbers it draws all seven. |
| `python export_values.py build/values` | Export the plotted coordinates separately. |
| `python make_article.py --model` | After weight download, check the installed models, Fig. 3 peak catalogues and Fig. 2/S1 feature calculations. |
| `python make_article.py --all --model` | Run both workflows in one environment. |

Use Python 3.12 for the pinned dependencies. The reference rendering used Apple silicon, NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0 and fontTools 4.69.1. The CPU checks used PyTorch 2.16.0 and h5py 3.16.0. On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. The broader [requirements.txt](requirements.txt) lists the original minimum dependencies for reuse. Older Python versions or alternate PyTorch builds may require compatible package versions. Their output fingerprints can differ.

Keep Python assertions enabled. If a numerical check fails, start with an unmodified checkout and a clean environment. If only hashes differ, inspect `build/comparison.json` and compare the named files using [the reference hashes](evaluation/reference_outputs.json). The seven reference PDFs are the figure assets embedded by the manuscript and supplement. The table references are the original LaTeX tabular environments, including headers, footnote markers and any bold entries, without captions. The 17 CSV references come from the corresponding figure-data export. A summary of the recomputed paired estimates is written to `build/checks/paired_summary.json`.

## Reading the results

The 600 recordings are grouped by earthquake. All recordings from one earthquake belong to one split. The archived names `development` and `historical` refer to validation and test data respectively. The test cohort has been used in prior evaluations.

| Split | Recordings | Earthquakes | Use |
| --- | ---: | ---: | --- |
| Training | 414 | 268 | Fitting and phase-specific lower-tertile contrast cutoffs |
| Validation | 72 | 44 | Three paired fits, sampling controls and rule selection |
| Test | 114 | 72 | Eight model configurations with 14 fits and two readouts |

**Table 1** holds interval peak selection fixed. The aligned model attains 42.21% weak P recall within ±0.1 s. Relative to the adapted backbone with interval peaks, the difference is +1.90 percentage points (paired 95% interval +0.65 to +3.32). Relative to the adapted backbone with local maxima, changing both components gives +0.42 points (−1.36 to +2.12). The corresponding labelled-channel F1 gain for both changes is +1.89 points (+1.13 to +2.78).

**Labelled-channel F1 and full-output F1** count different sets of unmatched reports. At ±0.5 s the aligned model with interval peaks scores 92.66% and 41.56% respectively. With aligned probabilities fixed, interval selection reduces unmatched picks on labelled channels from 24,761 to 16,540. Tolerances are applied during evaluation only.

**Tables 2 and 3** use paired validation fits. With both changes enabled, weak P recall is 39.14% and labelled-channel F1 is 93.75%. Under interval selection the three weak P changes after adding temporal sampling are −0.07, −0.31 and +7.28 points. Fit-level results and paired earthquake resampling answer different questions. Reported bootstrap intervals are conditional on the fitted models.

### Where the tables come from

| Tables | Inputs and calculations |
| --- | --- |
| 1, S5, S7 | [common_summary.py](evaluation/common_summary.py) pools the 3,192 test rows within each fit and averages fit metrics. It computes paired contrasts over 10,000 earthquake draws. [make_tables.py](evaluation/make_tables.py) checks them against the archived summary. |
| 2–3, S1–S2, S6 | The 864 validation rows provide four arms across three fits. [paired_uncertainty.py](evaluation/paired_uncertainty.py), [table3.py](scripts/table3.py) and [source_effects.py](evaluation/source_effects.py) verify intervals, fit-level changes and per-earthquake results. |
| S3 | [verify_s3.py](scripts/verify_s3.py) uses 12 sets of fit counts. Additional controls have per-record weak-phase counts and fit-level wide-window counts. |
| S4 | [historical.py](evaluation/historical.py) recomputes recall by group, tolerance and readout. |
| S8–S9 | [protocol_tables.py](evaluation/protocol_tables.py) checks the roster, contrast cutoffs, weak-reference denominators, comparison fits and checkpoint steps. [protocol.json](evaluation/protocol.json) supplies recorded training totals and protocol descriptions. Some training records contain two S curves. Their individual label counts are unavailable in the roster, so the training weak S total uses the archived count. |
| S10 | [verify_tables.py](evaluation/verify_tables.py) recomputes the four readouts from the three sets of validation counts per rule. |

The raw counts, recording IDs, original archive field names and locations of the measured examples are documented in [DATA_DICTIONARY.txt](evaluation/DATA_DICTIONARY.txt). The selected sections of Figures 1, 3 and 5 illustrate specific cases. Use Figure 4 and the pooled tables for comparisons across earthquakes. The ±100 ms window is 10 samples at 100 Hz. The 10-sample gap bridge is a separate selection setting.

## Fitted states and waveform inference

`python fetch_weights.py historical` installs only `picker/aligned_state.pt` for the test comparison. `python fetch_weights.py development` adds the three paired validation fits in `picker/development/`. `python fetch_weights.py all` does both. Each aligned state also supplies its own adapted backbone. Every downloaded file is checked before installation. If access to GitHub assets is restricted, place the four [v1.0.0 assets](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.0.0) at the paths in [weights.json](weights.json), then run the same download command to verify them locally.

The model checks run both variants of every installed state on the same included training excerpt. The test-comparison state also reproduces the channel-3805 training example, the E2 feature returned to both branches, 19 query times, all five source columns and their weights. The `example_record.py` HDF5 demonstration uses a separate crop starting at sample 2055 and channel 3283. The crop has different input context from a whole recording. Keep the returned indices crop-local or add those offsets for the original coordinates.

### Optional original recordings

The remaining commands require external files. Obtain the [SeisBench MLSubDAS dataset](https://seisbench.readthedocs.io/en/stable/pages/documentation/data/das_datasets.html#mlsubdas) using the [v0.13.0 loader](https://github.com/seisbench/seisbench/blob/v0.13.0/seisbench/data/mlsubdas.py). The article uses chunks 00–05. Check [recordings.csv](evaluation/data/recordings.csv) for chunk numbers and keys. Full records contain 12,000 time samples and 8,530–8,531 channels and require several GiB of memory. The driver reads float32 waveforms at `/records/<key>/record` with time first.

For the Figure 3 validation record, replace the waveform path below and run from the repository root after installing the model dependencies and all fitted states.

~~~sh
python picker/pick_record.py /path/to/records_00.hdf5 record_6 build/picks.npz --weights picker/development/fit_20261107.pt --encoder aligned --device cpu
~~~

The new NPZ contains structured arrays `local` and `interval` with fields `phase` (1 for P, 2 for S), `channel`, `sample` and `score`. Both indices are zero-based. Divide sample by 100 for seconds. Use `--encoder backbone` for the paired backbone, or `--device cuda` with a suitable PyTorch build. See [MODEL_GUIDE.txt](picker/MODEL_GUIDE.txt) for normalization, context and device details.

To check a complete recording against archived picks, `python scripts/replay_fig3.py /path/to/records_00.hdf5` uses validation event 11707305. With `/path/to/records_05.hdf5 --test` the script checks the additional TERRA example 11743232. Both checks verify the original waveform and state digests first. The quick start uses the supplied probability traces and counts and does not require either large file.

## Reuse

The paper release contains inference and evaluation code, measured excerpts, counts and four fitted states. It does not include a training pipeline, fitted weights for every external comparator or the full 600 waveforms. Please keep the [component notices](THIRD_PARTY.md) and cite the upstream method and dataset when using them.
