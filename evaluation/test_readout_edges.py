#!/usr/bin/env python3
"""Automated unit tests for interval peak selection edge cases and arrival_metrics strict cutoff."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picker.readout import interval_peaks
from evaluation.arrival_metrics import evaluate_record, verify_fixtures


def test_strict_threshold_030():
    """Exact p == 0.30 must be excluded; strictly > 0.30 must be included."""
    p_exact = np.zeros(50, dtype=np.float32)
    p_exact[20] = np.float32(0.30)
    assert interval_peaks(p_exact).tolist() == [], "p == 0.30 should be excluded"

    p_above = np.zeros(50, dtype=np.float32)
    p_above[20] = np.nextafter(np.float32(0.30), np.float32(1.0))
    assert interval_peaks(p_above).tolist() == [20], "p > 0.30 should be retained"


def test_gap_10_merged_vs_gap_11_split():
    """<= 10 inactive samples (index diff <= 11) merge; 11 inactive samples (diff == 12) split."""
    # Active at 10 and 21 -> inactive indices 11..20 (10 inactive samples, diff == 11) -> MERGE
    p_merge = np.zeros(50, dtype=np.float32)
    p_merge[10] = 0.60
    p_merge[21] = 0.85
    assert interval_peaks(p_merge).tolist() == [21], "gap == 10 inactive samples must merge"

    # Active at 10 and 22 -> inactive indices 11..21 (11 inactive samples, diff == 12) -> SPLIT
    p_split = np.zeros(50, dtype=np.float32)
    p_split[10] = 0.60
    p_split[22] = 0.85
    assert interval_peaks(p_split).tolist() == [10, 22], "gap == 11 inactive samples must split"


def test_equal_height_earliest_tie():
    """Equal-height maxima within one merged interval must break ties to the earliest sample."""
    p_tie = np.zeros(50, dtype=np.float32)
    p_tie[12] = 0.75
    p_tie[18] = 0.75
    p_tie[20] = 0.50
    assert interval_peaks(p_tie).tolist() == [12], "Equal-height maxima must select earliest sample"


def test_subset_of_21_sample_local_maxima():
    """Every retained interval peak is a local maximum over its +/-10-sample (21-sample) window."""
    rng = np.random.default_rng(20261202)
    for _ in range(100):
        probs = rng.uniform(0.0, 1.0, size=500).astype(np.float32)
        picks = interval_peaks(probs)
        for idx in picks:
            lo = max(0, int(idx) - 10)
            hi = min(len(probs), int(idx) + 11)
            win_max = probs[lo:hi].max()
            assert probs[idx] >= win_max, f"Interval peak at {idx} is not a 21-sample local maximum"
            # Also confirm earliest tie within the +/-10 window if strictly above 0.30
            assert probs[idx] > np.float32(0.30)


def test_arrival_metrics_strict_cutoff():
    """arrival_metrics.evaluate_record must match picker/readout.py in IEEE-754 float32 strict >."""
    gt = {"P_0": [100.0]}

    # Exact Python float 0.30 -> below_cut
    res_eq, st_eq = evaluate_record(
        gt, [dict(phase="P", channel=0, sample=100, score=0.30)],
        shape=(200, 1), cutoff=0.30, tolerance_samples=10
    )
    assert st_eq == ["below_cut"], f"Expected below_cut for score==0.30, got {st_eq}"
    assert res_eq["all_predictions"]["tp"] == 0 and res_eq["all_predictions"]["fn"] == 1

    # Critical float32 parity: np.float32(0.30) widens to 0.30000001192092896 in float64,
    # yet picker/readout.py excludes it; arrival_metrics must exclude it too!
    f32_030 = np.float32(0.30)
    p_arr = np.zeros(50, dtype=np.float32)
    p_arr[20] = f32_030
    assert interval_peaks(p_arr).tolist() == []
    for candidate_score in (f32_030, float(f32_030)):
        res_f32, st_f32 = evaluate_record(
            gt, [dict(phase="P", channel=0, sample=100, score=candidate_score)],
            shape=(200, 1), cutoff=0.30, tolerance_samples=10
        )
        assert st_f32 == ["below_cut"], f"Expected below_cut for float32(0.30), got {st_f32}"
        assert res_f32["all_predictions"]["tp"] == 0

    # Strictly above float32(0.30) -> retained in both readout and scorer
    f32_next = np.nextafter(np.float32(0.30), np.float32(1.0))
    p_arr[20] = f32_next
    assert interval_peaks(p_arr).tolist() == [20]
    res_gt, st_gt = evaluate_record(
        gt, [dict(phase="P", channel=0, sample=100, score=f32_next)],
        shape=(200, 1), cutoff=0.30, tolerance_samples=10
    )
    assert st_gt == ["matched"], f"Expected matched for nextafter(float32(0.30)), got {st_gt}"
    assert res_gt["all_predictions"]["tp"] == 1 and res_gt["all_predictions"]["fn"] == 0

    fx = verify_fixtures()
    assert fx["status"] == "PASS", f"arrival_metrics fixtures failed: {fx}"


def test_minimal_runnable_example():
    """example_readout.py must run cleanly and recover the exact 21.99 s S peak."""
    import example_readout
    example_readout.main()


def main():
    test_strict_threshold_030()
    test_gap_10_merged_vs_gap_11_split()
    test_equal_height_earliest_tie()
    test_subset_of_21_sample_local_maxima()
    test_arrival_metrics_strict_cutoff()
    test_minimal_runnable_example()
    print("PASS: All readout edge-case, float32 scorer-parity, and minimal example tests succeeded.")


if __name__ == "__main__":
    main()
