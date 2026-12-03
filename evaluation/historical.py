"""Regenerate historical recall estimates, paired earthquake intervals and reporting counts."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / 'data'
FITTED = ('deepsub_scratch', 'deepsub_imagenet', 'scratch', 'pretrained',
          'standard_tf', 'adapted', 'same_time', 'aligned', 'dual')
GROUPS = {'All': ('all',), 'Weak P + S': ('weak_P', 'weak_S'),
          'Weak P': ('weak_P',), 'Weak S': ('weak_S',)}
CONTRASTS = (
    ('aligned', 'adapted', ('difference_pp', 'low_pp', 'high_pp')),
    ('scratch', 'aligned', ('scratch_minus_aligned_pp', 'scratch_low_pp', 'scratch_high_pp')),
    ('aligned', 'same_time', ('aligned_minus_same_time_pp', 'time_low_pp', 'time_high_pp')),
    ('dual', 'aligned', ('readout_pp', 'readout_low_pp', 'readout_high_pp')),
    ('dual', 'adapted', ('combined_pp', 'combined_low_pp', 'combined_high_pp')),
)


def recall_summary():
    with (DATA / 'historical_record_counts.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    sources = sorted({row['source'] for row in rows})
    source_index = {source: i for i, source in enumerate(sources)}
    by_model = {model: [row for row in rows if row['model'] == model] for model in FITTED}
    assert len(sources) == 72 and all(len(records) == 114 for records in by_model.values())
    with (DATA / 'recordings.csv').open(newline='') as handle:
        cohort = {(row['record_identifier'], row['source_id']) for row in csv.DictReader(handle) if row['split']=='test'}
    assert all({(r['record'],r['source']) for r in records} == cohort for records in by_model.values())
    weights = np.random.default_rng(20261127).multinomial(
        len(sources), np.full(len(sources), 1 / len(sources)), size=10_000
    )
    for group, phase_fields in GROUPS.items():
        for tol in (10, 50):
            rates, draws, hits = {}, {}, {}
            for model, records in by_model.items():
                by_source = np.zeros((len(sources), 2))
                for r in records:
                    i = source_index[r['source']]
                    by_source[i, 0] += sum(float(r[f'{phase}_hit{tol}']) for phase in phase_fields)
                    by_source[i, 1] += sum(float(r[f'{phase}_n']) for phase in phase_fields)
                matches, references = by_source.sum(axis=0)
                rates[model] = 100 * matches / references
                hits[model] = matches
                counts = weights @ by_source
                draws[model] = 100 * np.divide(
                    counts[:, 0], counts[:, 1], out=np.full(len(weights), np.nan), where=counts[:, 1] > 0
                )
            result = dict(group=group, tolerance_s=tol / 100, references=int(references),
                          adapted_hits=int(hits['adapted']), aligned_hits=int(hits['aligned']), dual_hits=int(hits['dual']))
            result.update({model: rates[model] for model in ('scratch', 'adapted', 'aligned')})
            for first, second, fields in CONTRASTS:
                lower, upper = np.nanpercentile(draws[first] - draws[second], [2.5, 97.5])
                result.update(zip(fields, [rates[first] - rates[second], lower, upper]))
            result.update({model: rates[model] for model in FITTED if model not in result})
            yield result


def reporting_summary():
    # F1 is nonlinear. Form the pooled metric for each fitted model before averaging fits.
    with np.load(DATA / 'historical_fit_totals.npz', allow_pickle=False) as data:
        for model in (*FITTED, 'untrained'):
            counts = dict(zip(data['fields'], data[model].T))
            n = counts['all_n']
            matched = counts['all_hit50']
            unmatched = counts['full_unmatched']
            weak_p = 100 * counts['weak_P_hit10'] / counts['weak_P_n']
            yield dict(model=model, fits=len(n), references=int(n[0]),
                       recall50_pct=np.mean(100 * matched / n),
                       full_f1_pct=np.mean(200 * matched / (matched + n + unmatched)),
                       labelled_f1_pct=np.mean(200 * matched / (matched + n + counts['annotated_unmatched'])),
                       reports=np.mean(matched + unmatched), matched=np.mean(matched),
                       labelled_unmatched=np.mean(counts['annotated_unmatched']),
                       all_unmatched=np.mean(unmatched),
                       weak_P_10_min_pct=np.min(weak_p), weak_P_10_max_pct=np.max(weak_p))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reporting', action='store_true', help='write the reporting-load summary')
    arguments = parser.parse_args()
    rows = list(reporting_summary() if arguments.reporting else recall_summary())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
