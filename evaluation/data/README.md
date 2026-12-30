# Evaluation data for submarine DAS phase picking

This directory contains the Cook Inlet split, curve contrasts, counts and measured examples used in the paper. The versioned [v1.2.0 release](https://github.com/Sonder528/submarine-das-phase-picker/releases/tag/v1.2.0) also provides the fitted states. From the repository root, follow the [reproduction guide](../../REPRODUCING.md) to rebuild the five figures and three tables.

## Original recordings

[Xiao et al.](https://doi.org/10.1093/gji/ggag061) describe the MLSubDAS data, available through [SeisBench](https://seisbench.readthedocs.io/en/stable/pages/documentation/data/das_datasets.html#mlsubdas). The [v0.13.0 loader](https://github.com/seisbench/seisbench/blob/v0.13.0/seisbench/data/mlsubdas.py) identifies the dataset as CC BY 4.0. The analysis used chunks 00–05. Full two-minute waveforms and complete annotation arrays are available from that source. This directory includes selected excerpts and derived measurements.

Use `chunk` and `record_name` in [recordings.csv](recordings.csv) to find each record. The waveform array has 12,000 time samples at 100 Hz and 8,530 or 8,531 channels spaced 9.57 m apart. `source_id` identifies the earthquake. Two cables can record the same earthquake, and their recordings stay in the same split.

| Split | Recordings | Earthquakes | Use |
| --- | ---: | ---: | --- |
| `train` | 414 | 268 | Training and phase-specific thresholds |
| `dev` | 72 | 44 | Paired validation fits and rule selection |
| `test` | 114 | 72 | Retrospective comparisons on previously evaluated recordings |

## Locate each result

| Result | Primary inputs |
| --- | --- |
| Weak P and S cutoffs | [weak_training_contrast.csv](weak_training_contrast.csv) lists 695 curves. Empty contrasts are unrated. Linear lower tertiles use 159 eligible P and 434 eligible S curves. |
| Table 1 and Figure 4 | [shared_readout_counts.csv](shared_readout_counts.csv) contains 3,192 rows for 14 fits, 114 recordings and two selection rules. [Fit identities](shared_readout_fits.csv) and [paired estimates](shared_readout_summary.json) accompany the counts. |
| Tables 2 and 3 | [development_record_counts.csv](development_record_counts.csv) contains 864 rows for four combinations, three fits and 72 recordings. [factorial_development.json](factorial_development.json) contains the paired estimates. |
| Sampling and readout controls | [Sampling fit totals](sampling_fit_counts.csv), [per-record weak counts](sampling_control_counts.csv) and [candidate interval rules](interval_rule_counts.csv) |
| Figure 1 | [KKFLS 11731031](test_weakP_11731031.npz) contains the weak P section and the two pick sets. |
| Figure 2 | [Training crop](feature_input.npz), [head-1 geometry](Fig2_sample_times.json), [four-head trace](trace_11707188.npz) and [phase probabilities](feature_query.npz). The [worked example](../../METHODS.md) links each variable to the equations. |
| Figure 3 | [KKFLS 11707305](weak_interval.npz) and the [four-sample gap example](weak_gap.npz) |
| Figure 5 | [KKFLS and TERRA 11732373](test_weakS_11732373.npz) contains both weak S sections, reference curves and catalogues. |

See the [data dictionary](../DATA_DICTIONARY.txt) for units, coordinate conventions, checkpoint identifiers and diagnostic files. The [input manifest](../reference_outputs.json) lists SHA-256 digests. Preserve the [dataset and software attributions](../../THIRD_PARTY.md) when reusing these files.
