
"""Local 2-D deformable-attention control using the PhaseNet-DAS adapter budget."""
import math

import torch
from torch import nn
from torch.nn import functional as F


REFERENCE_COLUMNS = (-8, -4, 0, 4, 8)
TIME_LIMIT = 7.0
CHANNEL_LIMIT = 2.0
PARAMETERS = 9961


def interpolate(feature, time, channel):
    """Deterministic bilinear interpolation using explicit feature coordinates."""
    b, heads, width, nt, nc = feature.shape
    time = time.float().clamp(0, nt - 1)
    channel = channel.float().clamp(0, nc - 1)
    t0, c0 = time.floor().long(), channel.floor().long()
    t1, c1 = (t0 + 1).clamp(max=nt - 1), (c0 + 1).clamp(max=nc - 1)
    wt, wc = (time - t0)[:, :, None], (channel - c0)[:, :, None]
    flat = feature.flatten(-2)

    def gather(t, c):
        index = (t * nc + c).flatten(-2)[:, :, None].expand(-1, -1, width, -1)
        return torch.gather(flat, 3, index).reshape(b, heads, width, nt, nc).float()

    top = torch.lerp(gather(t0, c0), gather(t0, c1), wc)
    bottom = torch.lerp(gather(t1, c0), gather(t1, c1), wc)
    return torch.lerp(top, bottom, wt)


class GenericLocalDeformable(nn.Module):
    """Local DAT-style sampling at learnable 2-D offsets, including the centre."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(32)
        self.qk = nn.Conv2d(32, 64, 1, bias=False)
        self.value = nn.Conv2d(32, 32, 1, bias=False)
        self.offset_features = nn.Conv2d(32, 16, 3, padding=1)
        self.offset_mix = nn.Conv2d(16, 16, 1, groups=2, bias=False)
        self.offset_output = nn.Conv2d(16, 60, 1)
        self.continuous_bias = nn.Parameter(torch.zeros(4, 2))
        self.relative_bias = nn.Parameter(torch.zeros(4, 5))
        self.proj = nn.Conv2d(32, 32, 1, bias=False)
        nn.init.dirac_(self.offset_mix.weight, groups=2)
        nn.init.zeros_(self.offset_output.weight)
        nn.init.zeros_(self.offset_output.bias)
        assert sum(p.numel() for p in self.parameters()) == PARAMETERS

    def forward(self, x):
        b, width, nt, nc = x.shape
        assert width == 32
        z = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        q, k = (u.reshape(b, 4, 8, nt, nc) for u in self.qk(z).chunk(2, dim=1))
        v = self.value(x).reshape(b, 4, 8, nt, nc)
        key_value = torch.cat((k, v), dim=2)
        offsets = self.offset_output(self.offset_mix(F.gelu(self.offset_features(z))))
        dt, dx, bias = offsets.float().reshape(b, 3, 4, 5, nt, nc).tanh().unbind(1)
        time = torch.arange(nt, device=x.device, dtype=torch.float32)[None, None, :, None]
        channel = torch.arange(nc, device=x.device, dtype=torch.float32)[None, None, None, :]
        logits, values, validity = [], [], []
        for j, ref in enumerate(REFERENCE_COLUMNS):
            t = time + TIME_LIMIT * dt[:, :, j]
            c = channel + ref + CHANNEL_LIMIT * dx[:, :, j]
            if ref == 0:
                # Border padding keeps a centre key available for any offsets.
                mask = torch.ones_like(t, dtype=torch.bool)
            else:
                mask = (t >= 0) & (t <= nt - 1) & (c >= 0) & (c <= nc - 1)
            sample_k, sample_v = interpolate(key_value, t, c).split(8, dim=2)
            geometric = (dt[:, :, j] * self.continuous_bias[None, :, 0, None, None] +
                         dx[:, :, j] * self.continuous_bias[None, :, 1, None, None])
            score = (q.float() * sample_k).sum(2) / math.sqrt(8)
            score = score + bias[:, :, j] + geometric + self.relative_bias[None, :, j, None, None]
            logits.append(score)
            values.append(sample_v)
            validity.append(mask)
        attention = torch.stack(logits, dim=2).masked_fill(~torch.stack(validity, dim=2), -torch.inf).softmax(2)
        context = sum(attention[:, :, j, None] * values[j] for j in range(5))
        return x + self.gain * self.proj((context - v.float()).reshape(b, 32, nt, nc))


def cpu_fixture():
    """Compare sampling coordinates to an independent grid sampler, with offset gradients."""
    rng = torch.Generator().manual_seed(261126)
    feature = torch.randn(2, 4, 3, 11, 19, generator=rng)
    t = torch.arange(11)[None, None, :, None] + torch.randn(2, 4, 11, 19, generator=rng) * 1.75
    c = torch.arange(19)[None, None, None, :] + torch.randn(2, 4, 11, 19, generator=rng) * 1.25
    expected = F.grid_sample(feature.reshape(8, 3, 11, 19),
                             torch.stack((2*c/18-1, 2*t/10-1), dim=-1).reshape(8, 11, 19, 2),
                             padding_mode="border", align_corners=True).reshape_as(feature)
    got = interpolate(feature, t, c)
    torch.testing.assert_close(got, expected, atol=5e-6, rtol=1e-5)
    layer = GenericLocalDeformable()
    value = torch.randn(1, 32, 24, 30, generator=rng)
    assert torch.equal(layer(value), value)
    with torch.no_grad():
        layer.gain.fill_(0.5)
        layer.offset_output.bias.copy_(torch.linspace(-0.25, 0.25, 60))
    layer(value).square().mean().backward()
    grad = layer.offset_output.bias.grad.reshape(3, 4, 5)
    minima = dict(time=float(grad[0].abs().sum()), channel=float(grad[1].abs().sum()),
                  centre_time=float(grad[0,:,2].abs().sum()), centre_channel=float(grad[1,:,2].abs().sum()),
                  conditional_bias=float(grad[2].abs().sum()))
    assert min(minima.values()) > 0
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)
    return {"parameters": PARAMETERS, "independent_bilinear_max_abs_error": float((got-expected).abs().max()),
            "zero_gain_identity": True, "nonzero_gradient_l1": minima}
