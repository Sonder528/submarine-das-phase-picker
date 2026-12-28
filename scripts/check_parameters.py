"""Count the unique learned tensors of both models, excluding buffers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from picker.model import load_picker


def count(aligned):
    model = load_picker(aligned=aligned)
    return sum(t.numel() for t in model.parameters())


if __name__ == "__main__":
    backbone, aligned = count(False), count(True)
    extra = aligned - backbone
    assert (backbone, aligned, extra) == (10681027, 10690988, 9961)
    print(f"Backbone {backbone:,}, aligned {aligned:,}, difference {extra:,} "
          f"({100*extra/backbone:.3f}%)")
