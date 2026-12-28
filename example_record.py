"""Run the fitted picker on the retained validation excerpt 11710846 (a separate HDF5 demo) and save both catalogues."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New .npz file for the two crop-local catalogues.")
    args = cli.parse_args()
    output = args.output.resolve()
    if output.suffix != ".npz" or output.exists():
        cli.error("Choose a new output filename ending in .npz")
    weights = ROOT / "picker" / "aligned_state.pt"
    if not weights.is_file():
        cli.error("Download the test-benchmark fitted state with: python fetch_weights.py historical")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        record = Path(folder) / "example.h5"
        with np.load(ROOT / "evaluation/data/development_event.npz") as data, h5py.File(record, "w") as hdf:
            first_sample, _, first_channel, _ = map(int, data["bounds"])
            hdf["records/validation_demo/record"] = data["waveform"]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "2")
        subprocess.run([sys.executable, str(ROOT / "picker/pick_record.py"), str(record), "validation_demo",
                        str(output), "--weights", str(weights), "--encoder", "aligned", "--device", "cpu"],
                       env=env, check=True)
    with np.load(output) as result:
        print(f"Crop origin: sample {first_sample}, channel {first_channel}.")
        print(f"Local peaks: {len(result['local'])}; interval peaks: {len(result['interval'])}.")
        print(f"Zero-based crop coordinates saved to {output}")


if __name__ == "__main__":
    main()
