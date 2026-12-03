"""Native P/S arrival scoring. This module does not read waveforms or fit a rule.

All predictions above the declared cut are accounted for. Missing annotations
are disclosed through a secondary coverage partition, never used to discard
predictions from the full precision denominator. The independent unit for later
uncertainty estimates must be source_id, not channel or patch.
"""
from __future__ import annotations

import math
import re
import struct
from collections import defaultdict
from typing import Mapping, Sequence


def _as_float32(value: float) -> float:
    """Round a finite scalar to IEEE-754 float32 for exact parity with picker/readout.py."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def match_arrivals(truth: Sequence[float], prediction: Sequence[float], tolerance: float):
    """Maximum-cardinality 1:1 matching on an ordered time axis.

    Earliest feasible pairs break ties. This does not minimize timing error
    among equally large matchings. Return original input indices.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("finite, nonnegative tolerance required")
    if not all(math.isfinite(float(t)) for t in [*truth, *prediction]):
        raise ValueError("matching inputs must be finite")
    gt = sorted(enumerate(truth), key=lambda p: (p[1], p[0]))
    pr = sorted(enumerate(prediction), key=lambda p: (p[1], p[0]))
    i = j = 0
    pairs = []
    while i < len(gt) and j < len(pr):
        if pr[j][1] < gt[i][1] - tolerance:
            j += 1
        elif gt[i][1] < pr[j][1] - tolerance:
            i += 1
        else:
            pairs.append((gt[i][0], pr[j][0]))
            i += 1
            j += 1
    return pairs


def _counts(tp: int, fp: int, fn: int):
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def evaluate_record(
    annotations: Mapping[str, Sequence[float]],
    predictions: Sequence[Mapping],
    *,
    shape: tuple[int, int],
    cutoff: float,
    tolerance_samples: float,
    safe_background_end_sample: float | None = None,
):
    """Score one recording and return counts plus a status for every raw pick.

    Annotation keys are original P_0/S_0/S_1 instance names; values are arrival
    times in samples indexed by original channel. NaN means unannotated. Finite
    out-of-record GT remains an unmatchable FN and is disclosed separately.
    Prediction fields: phase ('P'/'S'), channel, sample, score. No spatial
    clustering, area filter, point adjustment, top-k cap or target union occurs.
    """
    nt, nx = shape
    if nt < 1 or nx < 1 or not 0 <= cutoff <= 1:
        raise ValueError("invalid shape or probability cut")
    if safe_background_end_sample is not None and not 0 <= safe_background_end_sample <= nt:
        raise ValueError("background prefix outside original recording")
    truth = defaultdict(list)
    details = {}
    invalid_gt = 0
    for instance, values in sorted(annotations.items()):
        if not re.fullmatch(r"[PS]_\d+", instance) or len(values) != nx:
            raise ValueError(f"unrecognized original annotation: {instance}")
        detail = dict(gt=0, matched=0, invalid_time=0, phase=instance[0])
        for channel, value in enumerate(values):
            t = float(value)
            if math.isnan(t):
                continue
            if not math.isfinite(t):
                raise ValueError("infinite annotation requires a recorded data decision")
            detail['gt'] += 1
            if not 0 <= t < nt:
                detail['invalid_time'] += 1
                invalid_gt += 1
            truth[instance[0], channel].append((instance, t))
        details[instance] = detail
    chosen = defaultdict(list)
    statuses = ['below_cut'] * len(predictions)
    for index, p in enumerate(predictions):
        phase, channel = p['phase'], int(p['channel'])
        t, score = float(p['sample']), float(p['score'])
        if phase not in ('P', 'S') or p['channel'] != channel:
            raise ValueError("unknown phase or fractional channel")
        if not (0 <= channel < nx and math.isfinite(t) and 0 <= t < nt):
            raise ValueError("invalid predicted coordinate; preserve as inference failure")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid predicted probability")
        # Compare in IEEE-754 float32 strict inequality to match picker/readout.py (scores > np.float32(0.30)).
        if _as_float32(score) > _as_float32(cutoff):
            chosen[phase, channel].append((index, t))
            statuses[index] = 'unmatched'
    by_class = {}
    residuals = []
    for phase in ('P', 'S'):
        ngt = npred = tp = fp_covered = fp_unannotated = 0
        for channel in range(nx):
            gt = truth[phase, channel]
            pr = chosen[phase, channel]
            ngt += len(gt)
            npred += len(pr)
            valid = [(i, t) for i, (_, t) in enumerate(gt) if 0 <= t < nt]
            pairs = match_arrivals([t for _, t in valid], [t for _, t in pr], tolerance_samples)
            tp += len(pairs)
            for ig, ip in pairs:
                instance, t = gt[valid[ig][0]]
                details[instance]['matched'] += 1
                pred_index, predicted_t = pr[ip]
                statuses[pred_index] = 'matched'
                residuals.append(predicted_t - t)
            unmatched = len(pr) - len(pairs)
            if gt:
                fp_covered += unmatched
                name = 'unmatched_annotated_phase_channel'
            else:
                fp_unannotated += unmatched
                name = 'unmatched_unannotated_phase_channel'
            for pred_index, _ in pr:
                if statuses[pred_index] == 'unmatched':
                    statuses[pred_index] = name
        by_class[phase] = {
            'all_predictions': _counts(tp, npred - tp, ngt - tp),
            'annotation_channel_partition': _counts(tp, fp_covered, ngt - tp),
            'unmatched_unannotated_phase_channel': fp_unannotated,
        }
    for d in details.values():
        d['channel_recall'] = d['matched'] / d['gt'] if d['gt'] else 0.0
        d['hit_at_half_original_points'] = d['gt'] > 0 and 2 * d['matched'] >= d['gt']
    tp = sum(v['all_predictions']['tp'] for v in by_class.values())
    fp = sum(v['all_predictions']['fp'] for v in by_class.values())
    fn = sum(v['all_predictions']['fn'] for v in by_class.values())
    assert tp + fp == sum(s != 'below_cut' for s in statuses)
    assert tp + fn == sum(v['gt'] for v in details.values())
    prefix_count = None if safe_background_end_sample is None else sum(
        s != 'below_cut' and float(p['sample']) < safe_background_end_sample
        for p, s in zip(predictions, statuses)
    )
    result = dict(all_predictions=_counts(tp, fp, fn), by_class=by_class,
                  original_phase_instances=details,
                  phase_instance_count=len(details),
                  phase_hits_at_half_original_points=sum(d['hit_at_half_original_points'] for d in details.values()),
                  empty_original_phase_instances=sum(d['gt'] == 0 for d in details.values()),
                  finite_out_of_record_gt_retained_as_fn=invalid_gt,
                  prearrival_prefix_pick_count=prefix_count,
                  safe_background_end_sample=safe_background_end_sample,
                  tolerance_samples=tolerance_samples, cutoff=cutoff,
                  matching_tie_rule='earliest feasible maximum-cardinality pairs; not minimum residual',
                  matched_absolute_error_samples=sum(abs(r) for r in residuals),
                  all_raw_predictions=len(predictions))
    return result, statuses


def verify_fixtures():
    """Independent exhaustive cardinality checks; not DAS/model performance."""
    from functools import lru_cache
    import random

    def exhaustive(gt, pr, tol):
        @lru_cache(None)
        def rec(i, used):
            if i == len(gt):
                return 0
            best = rec(i + 1, used)
            for j, t in enumerate(pr):
                if not used & (1 << j) and abs(gt[i] - t) <= tol:
                    best = max(best, 1 + rec(i + 1, used | (1 << j)))
            return best
        return rec(0, 0)

    rng = random.Random(20261106)
    for _ in range(1200):
        gt = [rng.randrange(-4, 9) / 2 for _ in range(rng.randrange(5))]
        pr = [rng.randrange(-4, 9) / 2 for _ in range(rng.randrange(6))]
        tol = rng.choice([0, .5, 1.0, 2.0])
        pairs = match_arrivals(gt, pr, tol)
        assert len(pairs) == exhaustive(gt, pr, tol)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})
    gt = {'P_0': [100.5, math.nan], 'S_0': [300., math.nan], 'S_1': [350., math.nan]}
    predictions = [dict(phase='P', channel=0, sample=100, score=.8),
                   dict(phase='P', channel=0, sample=101, score=.9),
                   dict(phase='S', channel=0, sample=325, score=.8),
                   dict(phase='S', channel=1, sample=10, score=.8),
                   dict(phase='P', channel=1, sample=5, score=.2)]
    result, statuses = evaluate_record(gt, predictions, shape=(400, 2), cutoff=.3,
                                       tolerance_samples=25, safe_background_end_sample=50)
    assert (result['all_predictions']['tp'], result['all_predictions']['fp'], result['all_predictions']['fn']) == (2, 2, 1)
    assert result['phase_hits_at_half_original_points'] == 2
    assert result['prearrival_prefix_pick_count'] == 1
    assert statuses[-1] == 'below_cut' and statuses[3] == 'unmatched_unannotated_phase_channel'
    result, _ = evaluate_record({'P_0': [-1, math.nan], 'S_0': [math.nan, math.nan]},
                               [], shape=(400, 2), cutoff=.3, tolerance_samples=50)
    assert result['all_predictions']['fn'] == 1
    assert result['phase_instance_count'] == 2 and result['empty_original_phase_instances'] == 1
    return dict(status='PASS', exhaustive_cardinality_fixtures=1200,
                accounting_fixtures=2, model_training_steps=0, das_records_scored=0)


if __name__ == '__main__':
    import json
    print(json.dumps(verify_fixtures(), indent=2))
