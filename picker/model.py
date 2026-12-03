"""Load a paired historical or development model in PyTorch. The upstream implementation is in backbone/."""
from collections import OrderedDict
from math import sqrt
from pathlib import Path

import torch
from torch import nn



def sample_in_time(feature, displacement, column_offset):
    """Linearly sample (batch, heads, features, time, columns) at fixed columns."""
    batch, heads, width, ntime, ncol = feature.shape
    time = torch.arange(ntime, dtype=torch.float32, device=feature.device)
    positions = time[None, None, :, None] + displacement.float()
    columns = torch.arange(ncol, device=feature.device) + column_offset
    valid = (positions >= 0) & (positions <= ntime - 1) & (columns >= 0) & (columns < ncol)
    lower = positions.floor().long()
    fraction = (positions - lower.float()).unsqueeze(2)
    columns = columns.clamp(0, ncol - 1)
    flat = feature.flatten(3)

    def values_at(t):
        indices = (t.clamp(0, ntime - 1) * ncol + columns).flatten(2)
        indices = indices.unsqueeze(2).expand(batch, heads, width, ntime * ncol)
        return torch.gather(flat, 3, indices).reshape_as(feature).float()

    left = values_at(lower)
    return left + (values_at(lower + 1) - left) * fraction, valid


class LocalAlignmentAttention(nn.Module):
    """Centre-anchored temporal deformations on five fixed feature columns."""
    offsets = (-8, -4, 0, 4, 8)

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(32)
        self.qk = nn.Conv2d(32, 64, 1, bias=False)
        self.value = nn.Conv2d(32, 32, 1, bias=False)
        self.offset_bias = nn.Conv2d(32, 20, 3, padding=1, bias=True)
        nn.init.zeros_(self.offset_bias.weight)
        nn.init.zeros_(self.offset_bias.bias)
        self.relative_bias = nn.Parameter(torch.zeros(4, 5))
        self.proj = nn.Conv2d(32, 32, 1, bias=False)
        self.register_buffer("spatial_offsets", torch.tensor(self.offsets))
        self.register_buffer("center_shift_mask", torch.tensor([1., 1., 0., 1., 1.]).reshape(1, 1, 5, 1, 1))

    def forward(self, x):
        batch, _, ntime, ncol = x.shape
        head_shape = (batch, 4, 8, ntime, ncol)
        normalized = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        q, k = (v.reshape(head_shape) for v in self.qk(normalized).chunk(2, dim=1))
        v = self.value(x).reshape(head_shape)
        bias = self.offset_bias(normalized).float().reshape(batch, 4, 5, ntime, ncol).tanh()
        displacement = 7.0 * bias * self.center_shift_mask
        scores, values, masks = [], [], []
        for j, offset in enumerate(self.offsets):
            key, valid = sample_in_time(k, displacement[:, :, j], offset)
            value, _ = sample_in_time(v, displacement[:, :, j], offset)
            score = (q.float() * key).sum(2) / sqrt(8.0)
            scores.append(score + bias[:, :, j] + self.relative_bias[:, j][None, :, None, None])
            values.append(value)
            masks.append(valid)
        scores = torch.stack(scores, dim=2).masked_fill(~torch.stack(masks, dim=2), float("-inf"))
        weights = scores.softmax(2)
        context = sum(weights[:, :, j, None] * values[j] for j in range(5))
        correction = self.proj((context - v.float()).reshape(batch, 32, ntime, ncol))
        return x + self.gain * correction


def load_picker(aligned=True, weights=None):
    """Load the aligned picker or its fitted backbone before insertion."""
    if __package__:
        from .backbone.phasenet_das import build_model
    else:
        from backbone.phasenet_das import build_model

    weights = Path(weights) if weights else Path(__file__).with_name("aligned_state.pt")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    network = build_model()
    if aligned:
        original = network.backbone.encoder12
        network.backbone.encoder12 = nn.Sequential(OrderedDict([
            ("base", original), ("alignment", LocalAlignmentAttention())
        ]))
    else:
        state = {name.replace("encoder12.base.", "encoder12."): value
                 for name, value in state.items() if "encoder12.alignment." not in name}
    network.load_state_dict(state, strict=True)
    return network.eval()
