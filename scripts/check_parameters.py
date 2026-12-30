"""Count the unique learned tensors of both models, excluding buffers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from picker.model import LocalAlignmentAttention, load_picker
from picker.deformable_control import GenericLocalDeformable


def count(aligned):
    model = load_picker(aligned=aligned)
    return sum(t.numel() for t in model.parameters())


if __name__ == "__main__":
    backbone, aligned = count(False), count(True)
    extra = aligned - backbone
    assert (backbone, aligned, extra) == (10681027, 10690988, 9961)
    for layer in (LocalAlignmentAttention(), GenericLocalDeformable()):
        assert sum(p.numel() for p in layer.parameters()) == extra
    print(
        f"Backbone {backbone:,}, aligned {aligned:,}, difference {extra:,} "
        f"({100 * extra / backbone:.3f}%)"
    )
