"""Fixed MLSubDAS readouts for one phase on one native channel at 100 Hz."""
import numpy as np

def interval_peaks(probability):
    """Return the original highest-scoring sample of each response interval."""
    scores = np.asarray(probability, dtype=np.float32)
    if scores.ndim != 1:
        raise ValueError("Pass one phase and channel at a time")
    active = np.flatnonzero(scores > np.float32(0.30))
    if not active.size:
        return np.empty(0, dtype=np.int64)
    runs = np.split(active, np.flatnonzero(np.diff(active) > 11) + 1)
    return np.asarray([run[np.argmax(scores[run])] for run in runs], dtype=np.int64)
