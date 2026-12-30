"""Check Eqs. (4)–(8) against a direct, one-query-at-a-time calculation."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from picker.model import LocalAlignmentAttention


def reference(layer, features):
    """Use explicit loops and omit out-of-grid keys before normalising the weights."""
    x = features[0].numpy().astype(np.float64)
    _, nt, nx = x.shape
    scale = layer.norm.weight.numpy()[:, None, None]
    location = layer.norm.bias.numpy()[:, None, None]
    z = (x - x.mean(0)) / np.sqrt(x.var(0) + layer.norm.eps) * scale + location
    padded = np.pad(z, ((0, 0), (1, 1), (1, 1)))

    def pointwise(module, v):
        return np.einsum("ab,btj->atj", module.weight.numpy()[:, :, 0, 0], v)

    query, key = np.split(pointwise(layer.qk, z), 2)
    value = pointwise(layer.value, x)
    conv = layer.offset_bias
    result = x.copy()
    sizes = set()
    for t in range(nt):
        for col in range(nx):
            patch = padded[:, t : t + 3, col : col + 3]
            logits = np.einsum("ocij,cij->o", conv.weight.numpy(), patch) + conv.bias.numpy()
            bias = np.tanh(logits).reshape(4, 5)
            updates = []
            for h in range(4):
                indices = slice(8 * h, 8 * h + 8)
                scores, vectors = [], []
                for j, d in enumerate((-8, -4, 0, 4, 8)):
                    u = t if d == 0 else t + 7 * bias[h, j]
                    if not (0 <= u <= nt - 1 and 0 <= col + d < nx):
                        continue
                    lower = math.floor(u)
                    frac = u - lower

                    def interpolate(field):
                        v = field[indices, lower, col + d]
                        if frac == 0:
                            return v
                        return v * (1 - frac) + field[indices, lower + 1, col + d] * frac

                    dot = query[indices, t, col] @ interpolate(key) / math.sqrt(8)
                    scores.append(dot + bias[h, j] + layer.relative_bias[h, j].item())
                    vectors.append(interpolate(value))
                sizes.add(len(scores))
                weights = np.exp(scores - np.max(scores))
                weights /= weights.sum()
                updates.append(weights @ np.array(vectors) - value[indices, t, col])
            change = layer.proj.weight.numpy()[:, :, 0, 0] @ np.concatenate(updates)
            result[:, t, col] += layer.gain.item() * change
    return result, sizes


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(177)
    layer = LocalAlignmentAttention().eval()
    assert tuple(layer.offset_bias.weight.shape) == (20, 32, 3, 3)
    assert layer.offset_bias.bias.shape == (20,)
    assert sum(p.numel() for p in layer.parameters()) == 9961
    x = torch.randn(1, 32, 9, 17)
    assert torch.equal(layer(x), x)
    # Exercise nonzero centre biases, fractional reads and both grid boundaries.
    layer.offset_bias.weight.normal_(0, 0.01)
    layer.offset_bias.bias.copy_(torch.linspace(-0.6, 0.6, 20))
    layer.relative_bias.normal_(0, 0.2)
    layer.gain.fill_(0.7)
    expected, sizes = reference(layer, x)
    observed = layer(x)[0].numpy()
    assert sizes == {1, 2, 3, 4, 5}
    np.testing.assert_allclose(observed, expected, atol=3e-6, rtol=2e-6)
    assert torch.equal(layer(x[:, :, :1, :1]), x[:, :, :1, :1])
    error = np.max(np.abs(expected - observed))
    print(f"Sampling grid: 153 queries, four heads, 1–5 valid columns. Max absolute error {error:.2g}.")


if __name__ == "__main__":
    main()
