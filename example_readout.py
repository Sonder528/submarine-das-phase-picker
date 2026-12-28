"""Apply interval peaks to the measured training-side example from Figure S2a."""
import json
from pathlib import Path

import numpy as np

from picker.readout import interval_peaks


def main():
    data = Path(__file__).resolve().parent / "evaluation/data/episode_example.json"
    example = json.loads(data.read_text())
    probability = np.asarray(example["values"], dtype=np.float32)
    peak_samples = interval_peaks(probability) + example["first_sample"]
    assert peak_samples.tolist() == [example["apex"]]
    for sample in peak_samples:
        value = probability[sample - example["first_sample"]]
        print(f"{example['phase']} sample {sample}, {sample/example['frequency']:.2f} s, "
              f"probability {value:.3f}")


if __name__ == "__main__":
    main()
