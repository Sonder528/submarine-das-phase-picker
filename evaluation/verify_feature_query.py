"""Verify the plotted model outputs from the supplied example on CPU.

python verify_feature_query.py PATH_TO_PICKER_DIRECTORY
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main(model_directory, export_phase_fields=False, export_alignment_example=False):
    sys.path.insert(0, str(model_directory.resolve()))
    from model import load_picker, sample_in_time

    data_dir = Path(__file__).resolve().parent / "data"
    torch.set_num_threads(2)
    model = load_picker()
    backbone = model.backbone
    module = backbone.encoder12.alignment
    assert sum(p.numel() for p in module.parameters()) == 9961
    activations = {}
    features = {}
    branches = {}

    def save_aligned(layer, args, output):
        branches["aligned"] = output
        features["aligned_grid"] = output

    def check_deeper_input(layer, args):
        assert torch.equal(args[0], branches["aligned"]), "E3 input differs from aligned E2"

    def check_concatenation(decoder, skip):
        def observe(layer, args):
            upsampled, lateral = args[0].chunk(2, dim=1)
            assert torch.equal(upsampled, branches.pop(decoder)), decoder
            assert torch.equal(lateral, branches.pop(skip)), skip
        return observe

    def store_map(name):
        def observe(layer, args, output):
            assert output.shape[1] == 16 * 2 ** (int(name[1]) - 1), name
            activations[name] = output[0].float().square().mean(0).sqrt().numpy()
            if name not in ("E2", "E5"):
                branches[name] = output
        return observe

    def store_input(layer, args):
        features["query_grid"] = args[0]

    layers = {"E1": backbone.input_conv, "E2": backbone.encoder12.base,
              "E3": backbone.encoder23, "E4": backbone.encoder34, "E5": backbone.encoder45,
              "D4": backbone.upconv54, "D3": backbone.decoder43,
              "D2": backbone.decoder32, "D1": backbone.decoder21}
    for level in range(1, 6):
        convs = [op for op in layers["E"+str(level)] if isinstance(op, torch.nn.Conv2d)]
        assert len(convs) == 2
        assert [op.kernel_size for op in convs] == [(7, 7), (7, 7)]
        assert [op.stride for op in convs] == [(4, 4), (1, 1)]
    for level in range(1, 5):
        up = [op for op in layers["D"+str(level)] if isinstance(op, torch.nn.ConvTranspose2d)]
        assert len(up) == 1 and up[0].stride == (4, 4) and up[0].kernel_size == (7, 7)
    assert backbone.output_conv[0].kernel_size == (7, 7)
    assert backbone.output_upsample.mode == "bilinear" and tuple(backbone.output_upsample.scale_factor) == (4.,4.)
    assert model.classifier.layers.kernel_size == (7, 7) and model.classifier.layers.out_channels == 3
    hooks = [layer.register_forward_hook(store_map(name)) for name, layer in layers.items()]
    hooks.append(module.register_forward_pre_hook(store_input))
    hooks.append(module.register_forward_hook(save_aligned))
    hooks.append(backbone.encoder23.register_forward_pre_hook(check_deeper_input))
    for following, decoder, skip in (
        (backbone.decoder43, "D4", "E4"), (backbone.decoder32, "D3", "E3"),
        (backbone.decoder21, "D2", "aligned"), (backbone.output_conv, "D1", "E1"),
    ):
        hooks.append(following.register_forward_pre_hook(check_concatenation(decoder, skip)))
    with np.load(data_dir / "feature_input.npz") as cropped, np.load(data_dir / "feature_query.npz") as expected, torch.inference_mode():
        meta = json.loads(str(expected["metadata"]))
        t, x = meta["grid_query"]
        ch = meta["channel"] - meta["crop_start"][1]
        raw = torch.from_numpy(cropped["preprocessed"])[None, None]
        probabilities = model({"data": raw})["phase"].softmax(1)[0].cpu().numpy()
        assert not branches, "A plotted skip was never consumed"
        np.testing.assert_allclose(probabilities[:, :, ch], expected["time_probabilities"], atol=2.e-5, rtol=1.e-5)
        fields = probabilities[1:].reshape(2, 256, 8, 128, 8).mean(axis=(2, 4))
        field_path = data_dir / "feature_probabilities.npz"
        if export_phase_fields:
            np.savez_compressed(field_path, probabilities=fields)
        with np.load(field_path) as stored:
            np.testing.assert_allclose(fields, stored["probabilities"], atol=2.e-5, rtol=1.e-5)
        for name, values in activations.items():
            np.testing.assert_allclose(values, expected[name], atol=3.e-5, rtol=2.e-5)
        field = features["query_grid"]
        _, _, nt, nx = field.shape
        z = module.norm(field.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        q, k = (a.reshape(1, 4, 8, nt, nx) for a in module.qk(z).chunk(2, dim=1))
        bias = module.offset_bias(z).reshape(1, 4, 5, nt, nx).float().tanh()
        delta = 7 * bias * module.center_shift_mask
        v = module.value(field).reshape(1, 4, 8, nt, nx)
        scores, sampled_values, sampled_keys = [], [], []
        for j, dx in enumerate(module.offsets):
            key, valid = sample_in_time(k, delta[:, :, j], dx)
            assert valid[0, :, t, x].all()
            value, _ = sample_in_time(v, delta[:, :, j], dx)
            sampled_keys.append(float(key[0, 0, 0, t, x]))
            sampled_values.append(float(value[0, 0, 0, t, x]))
            prod = (q[0, :, :, t, x] * key[0, :, :, t, x]).sum(1) / (8 ** .5)
            scores.append(prod + bias[0, :, j, t, x] + module.relative_bias[:, j])
        attention = torch.stack(scores, dim=1).softmax(1)
        # Independent scalar interpolation on each full eight-component head,
        # followed by a NumPy reconstruction of all 32 entries of F-prime.
        # This also checks that the gate scales the learned correction alone.
        fitted_keys = np.empty((4, 5, 8))
        fitted_values = np.empty((4, 5, 8))
        for h in range(4):
            for j, dx in enumerate(module.offsets):
                pos = np.float32(t) + delta[0, h, j, t, x].numpy()
                lo = int(np.floor(pos))
                frac = float(pos - lo)
                for source, dest in ((k, fitted_keys), (v, fitted_values)):
                    left, right = source[0, h, :, lo:lo+2, x+dx].numpy().T
                    dest[h, j] = (1-frac)*left + frac*right
        logits = np.einsum("hi,hdi->hd",q[0, :, :, t, x].numpy(),fitted_keys) / np.sqrt(8.)
        logits += bias[0, :, :, t, x].numpy() + module.relative_bias.numpy()
        weights_np = np.exp(logits - logits.max(1, keepdims=True))
        weights_np /= weights_np.sum(1, keepdims=True)
        contrast = np.einsum("hd,hdi->hi",weights_np,fitted_values-v[0, :, :, t, x].numpy()[:,None,:])
        projected = module.proj.weight[:, :, 0, 0].numpy() @ contrast.reshape(32)
        residual = field[0, :, t, x].numpy() + float(module.gain)*projected
        np.testing.assert_allclose(residual,features["aligned_grid"][0, :, t, x].numpy(),rtol=2.e-5,atol=5.e-6)
        np.testing.assert_allclose(delta[0, :, :, t, x].numpy(), expected["offsets"], atol=1.e-5)
        np.testing.assert_allclose(attention.numpy(), expected["attention"], atol=1.e-5)
        np.testing.assert_allclose(k[0, 0, 0, t-7:t+8, x-8].numpy(), expected["keytrace"], atol=1.e-5)
        # Store one independently reproducible component of the key and value
        # projections, before the sampler, on the five actual column indices.
        steps = np.arange(-18, 19)
        columns = np.asarray(module.offsets)
        key_traces = np.stack([k[0, 0, 0, t-18:t+19, x+dx].numpy() for dx in columns])
        value_traces = np.stack([v[0, 0, 0, t-18:t+19, x+dx].numpy() for dx in columns])
        displacements = delta[0, 0, :, t, x].numpy()
        # NumPy interpolation on the five independent traces must reproduce
        # the model gather at the fractional sample, for both projections.
        for traces, output in ((key_traces, sampled_keys), (value_traces, sampled_values)):
            gathered = [np.interp(d, steps, trace) for d, trace in zip(displacements, traces)]
            np.testing.assert_allclose(gathered, output, atol=3.e-6, rtol=2.e-5)
        values = np.asarray(sampled_values)
        centre = float(v[0, 0, 0, t, x])
        weights = attention[0].numpy()
        contribution = weights * (values - centre)
        np.testing.assert_allclose(float(contribution.sum()), np.dot(weights, values)-centre, atol=2.e-6)
        example = dict(steps=steps, columns=columns, key_traces=key_traces, value_traces=value_traces,
                       sampled_keys=np.asarray(sampled_keys), sampled_values=values, centre_value=centre,
                       contributions=contribution)
        example_path = data_dir / "five_column_example.npz"
        if export_alignment_example:
            np.savez_compressed(example_path, **example)
        with np.load(example_path) as stored:
            for key, measured in example.items():
                np.testing.assert_allclose(measured, stored[key], atol=2.e-5, rtol=2.e-5)
    for hook in hooks:
        hook.remove()
    before = load_picker(aligned=False)
    def inherited(state):
        return {key.replace("encoder12.base.", "encoder12."): value
                for key, value in state.items() if "encoder12.alignment." not in key}
    states = inherited(model.state_dict())
    assert states.keys() == before.state_dict().keys()
    assert all(torch.equal(states[key], val) for key, val in before.state_dict().items())
    print("Verified the convolution and upsampling operators, the 32-component gated output at the illustrated query, the paired model loaders, both branches of the aligned feature, four decoder concatenations, nine stage widths and activation maps, two phase-probability fields, three probability traces, 20 offsets, 20 weights and five pairs of feature traces, their interpolated samples and weighted contributions.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_directory", type=Path)
    cli.add_argument("--export-phase-fields", action="store_true",
                     help="Regenerate the binned P and S probability fields before checking them.")
    cli.add_argument("--export-alignment-example", action="store_true",
                     help="Regenerate the five-column key, value and contribution arrays.")
    args = cli.parse_args()
    main(args.model_directory, args.export_phase_fields, args.export_alignment_example)
