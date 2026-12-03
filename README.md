# Submarine DAS phase picking

Code, measured examples, and archived per-record counts for *Centre-Anchored Temporal Sampling and Interval Peak Selection for Weak Seismic Arrivals on Submarine Fibre*.

The method makes two targeted additions to PhaseNet-DAS:
1. **Centre-anchored temporal sampling at encoder stage E2** (+9,961 trainable parameters; 10,681,027 to 10,690,988): the target channel stays fixed while each attention head learns continuous sampling times on four neighbouring channels, returning the updated feature map to both E3 and the D2 skip connection.
2. **Interval peak selection**: above-threshold probability intervals (strict threshold `> 0.30`, bridging up to 10 inactive samples) report a single native probability maximum per interval, breaking exact ties to the earliest sample.

## Quick start: minimal interval-peak example (CPU, NumPy only)

From a repository checkout, create a Python 3.10+ environment (verified on Python 3.11):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26"
python example_readout.py
```

Expected output:

```text
S sample 2199, 21.99 s, probability 0.587
```

This reproduces the Figure 2c S-wave probability trace on channel 3 of training recording `11707188`, where two local maxima (samples 2186 and 2199 at 100 Hz) belong to one above-threshold interval (`trough = 0.555 > 0.30`) and collapse to the higher original peak at 21.99 s.

## Verify all tables and rebuild all five manuscript figures (CPU)

Install the full environment and run the master verification script:

```bash
python -m pip install -r requirements.txt
python make_article.py --all --output build
```

This command runs entirely on CPU using the compact evaluation archives in `evaluation/data/` and:
- executes the readout and scorer edge-case unit tests (`evaluation/test_readout_edges.py`, covering strict IEEE-754 float32 `> 0.30` parity, 10- vs 11-sample gap bridging, and earliest-tie selection);
- verifies all cells of Main Tables 1–2, Supplement Tables S1–S8, paired 10,000-draw earthquake bootstraps, and the per-event contributions (`evaluation/verify_tables.py`, `evaluation/make_tables.py`, `evaluation/source_effects.py`);
- writes the LaTeX tables to `build/tables/` (`table1_test_benchmark.tex`, `table2_validation_ablation.tex`, `tableS7_all_recall.tex`) and supporting tables to `build/supplement/`;
- rebuilds all five manuscript figures (`Fig1.pdf`–`Fig5.pdf` and 300 dpi PNGs) in `build/figures/` using the scripts in `scripts/`.

| Analysis | Partition (archive key) | Key results verified |
| --- | --- | --- |
| Table 1 & Fig. 3 (test benchmark) | 114 test recordings, 72 earthquakes (`historical`) | Interval peaks at strict `> 0.30` across all eight configurations. Aligned E2 reaches **42.21%** weak P recall at ±0.1 s (+1.90 pp vs adapted backbone 40.31%, 95% CI +0.65 to +3.32; +1.59 pp vs equal-capacity same-time attention 40.62%, 95% CI +0.29 to +3.24), **92.66%** labelled-channel F1 at ±0.5 s, and **41.56%** full-output F1 at ±0.5 s. Switching the fixed aligned probabilities from local maxima to interval peaks cuts labelled-channel unmatched picks from 24,761 to 16,540 (−33.20%) and raises labelled-channel F1 from 91.58% to 92.66% (+1.08 pp). |
| Table 2 & Fig. 4 (validation ablation) | 72 validation recordings, 44 earthquakes (`development`) | Three paired fits across four configurations. Combining E2 alignment and interval peak selection yields **39.14%** weak P recall at ±0.1 s and **93.75%** labelled-channel F1 at ±0.5 s. |
| Figs. 1, 2 & 5 (measured examples) | Test `11731031`, train `11707188`, validation `11710846` | Fig. 1 weak P residuals (155/600 vs 286/600 within ±0.1 s); Fig. 2 architecture, Head-1 five-channel feature merge (0.195 → 0.244; +0.131), and interval readout; Fig. 5 weak S diagnostic across all 83 labelled channels (83/83 vs 12/83 within ±0.1 s). |

*Terminology note*: archived count files and CLI groups retain the original internal keys `historical` (the 114 test recordings) and `development` (the 72 validation recordings). Full provenance and column definitions are given in [evaluation/DATA_DICTIONARY.txt](evaluation/DATA_DICTIONARY.txt).

## Download weights and verify the forward pass (Fig. 2b)

Fitted model states are hosted as versioned assets on GitHub Release [`v1.0.0`](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.0.0) and checked against SHA-256 digests in [weights.json](weights.json).

```bash
python fetch_weights.py historical
python evaluation/verify_feature_query.py picker
python evaluation/measure_reads.py picker
```

- `python fetch_weights.py historical` downloads and verifies `picker/aligned_state.pt` (40.8 MiB, used for Table 1 and Fig. 2b).
- `python fetch_weights.py development` downloads the three paired validation fits in `picker/development/` (Table 2).
- `python fetch_weights.py all` installs all four checkpoints (163.3 MiB total). Each state dictionary also contains its matching adapted backbone.

The CPU forward check verifies the 9,961-parameter E2 alignment layer, the fixed centre query (channel 3805 at 8.80 s), both E2 return paths (to E3 and D2), and the Head-1 weighted feature value (0.195298 simultaneous vs 0.243617 learned, before centre subtraction and projection).

## Run end-to-end inference on a waveform excerpt (Fig. 5)

After downloading `picker/aligned_state.pt` above, run the portable HDF5 inference workflow on the measured Figure 5 weak-S crop (`evaluation/data/development_event.npz`, KKFLS):

```bash
python example_record.py build/figure5-picks.npz
```

On the 261-sample, 512-channel crop this outputs both local-maxima and interval-peak catalogues in crop-local zero-based coordinates (add 2,055 to sample indices and 3,283 to channel indices to recover full-recording coordinates; note that manuscript metrics and Fig. 5 use full-recording predictions rather than isolated crops).

## Pick a complete MLSubDAS HDF5 recording

Recording identifiers and chunk keys are listed in `evaluation/data/recordings.csv`. After obtaining an MLSubDAS HDF5 chunk (stored at `/records/<key>/record` with shape `(time, channels)` and dtype `float32`), run:

```bash
python picker/pick_record.py path/to/waveforms.h5 record_0 picks.npz \
  --weights picker/aligned_state.pt --encoder aligned --device cpu
```

The output `.npz` stores two structured arrays, `local` and `interval`, with columns `(phase, channel, sample, score)` where `phase` is `1` for P and `2` for S, indices are zero-based, and time in seconds is `sample / 100`. Pass `--encoder backbone` for the paired adapted backbone or `--device cuda` on a GPU. Full 12,000-sample recordings (~8,530 channels) require several GiB of RAM. Additional details are in [picker/MODEL_GUIDE.txt](picker/MODEL_GUIDE.txt).

## Repository layout

- `picker/` — Model definition (`model.py`), strict interval peak selection (`readout.py`), equal-capacity 2D control (`deformable_control.py`), HDF5 inference driver (`pick_record.py`), and upstream PhaseNet-DAS backbone (`backbone/`).
- `evaluation/` — Scorer (`arrival_metrics.py`), unit tests (`test_readout_edges.py`), full table audit (`verify_tables.py`), bootstrap/control checks (`make_tables.py`, `source_effects.py`, `historical.py`, `common_summary.py`, `paired_uncertainty.py`), CPU forward checks (`verify_feature_query.py`, `measure_reads.py`), and the 26 archived data files in `evaluation/data/`.
- `scripts/` — Standalone plotting scripts reproducing Figures 1–5 (`plot_fig1_real_weakP.py` to `plot_fig5_failure_diagnostic.py`).
- `make_article.py`, `fetch_weights.py`, `example_readout.py`, `example_record.py` — Top-level reproducibility and usage entry points.

## Licences and attribution

- Authors' original code (E2 temporal sampling layer, interval peak readout, evaluation, tests, and plotting scripts): [MIT License](LICENSE).
- Upstream PhaseNet-DAS backbone (`picker/backbone/`), starting weights (`licenses/AI4EPS-models-MIT.txt`), and MLSubDAS waveform excerpts (CC BY 4.0): see [THIRD_PARTY.md](THIRD_PARTY.md) and [picker/backbone/LICENSE](picker/backbone/LICENSE).
- Dataset publication: Xiao et al. (2026), *Geophysical Journal International*, https://doi.org/10.1093/gji/ggag061 · [MLSubDAS on SeisBench](https://seisbench.readthedocs.io/en/stable/_modules/seisbench/data/mlsubdas.html).
