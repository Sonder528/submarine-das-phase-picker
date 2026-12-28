"""Check every installed release state and both model variants on one training excerpt."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from picker.model import load_picker


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    weights = json.loads((ROOT / "weights.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "evaluation/data/feature_input.npz", allow_pickle=False) as data:
        trace = torch.from_numpy(data["preprocessed"])[None, None]
    count = 0
    for name, entry in weights.items():
        path = ROOT / entry["path"]
        if name != "aligned_state.pt" and not path.exists():
            continue
        if not path.is_file():
            raise FileNotFoundError("Run python fetch_weights.py historical or python fetch_weights.py all.")
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Wrong size or SHA-256 for {name}")
        for aligned in (False, True):
            model = load_picker(aligned=aligned, weights=path)
            assert sum(p.numel() for p in model.parameters()) == (10690988 if aligned else 10681027)
            prob = model({"data": trace})["phase"].softmax(1)
            assert prob.shape == (1, 3, *trace.shape[2:]) and torch.isfinite(prob).all()
            torch.testing.assert_close(prob.sum(1), torch.ones_like(prob[:, 0]))
            del model, prob
        print(f"{name}: digest, strict loading and CPU forward passes for both variants passed.")
        count += 1
    print(f"Verified {count}/{len(weights)} fitted states on the same training crop.")
    if count < len(weights):
        print("Optional: fetch all four states with python fetch_weights.py all.")


if __name__ == "__main__":
    main()
