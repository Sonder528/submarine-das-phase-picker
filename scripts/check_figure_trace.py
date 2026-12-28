"""Verify the single training-crop trace used by Figures 2 and S1, using CPU only.
Run python fetch_weights.py historical first, or supply an extracted Supplement S2.
There is no training, recalibration, new event selection or whole-record inference.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def verify(S2, output=None):
    archive = S2.resolve()
    code = archive / "code" if (archive / "code/picker").is_dir() else archive
    base = archive / "data/evaluation/data" if code != archive else archive / "evaluation/data"
    source = Path(__file__).resolve().parents[1] / "evaluation/data/trace_11707188.npz"
    state_path = code / "picker/aligned_state.pt"
    if not state_path.is_file():
        raise SystemExit("Run python fetch_weights.py historical, or pass --archive /path/to/S2.")
    digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
    if digest != "f375293669d3194a4925a3267de888aa9259c7941732948b4ede50bf81772070":
        raise ValueError("Unexpected aligned checkpoint")
    sys.path.insert(0, str(code))
    import torch
    from picker.model import load_picker

    torch.set_num_threads(2)
    state = {}

    def save_io(_, args, out):
        state["before"] = args[0]
        state["after"] = out

    with torch.inference_mode():
        model = load_picker()
        m = model.backbone.encoder12.alignment
        hook = m.register_forward_hook(save_io)
        raw = torch.from_numpy(np.load(base / "feature_input.npz")["preprocessed"])[None, None]
        prob = model({"data": raw})["phase"].softmax(1)[0].numpy()
        hook.remove()
        f = state["before"]
        E = f[0].numpy()
        Eout = state["after"][0].numpy()
        z = m.norm(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        Q, K = [a.reshape(4, 8, 128, 64).numpy() for a in m.qk(z).chunk(2, dim=1)]
        V = m.value(f).reshape(4, 8, 128, 64).numpy()
        t, x = 55, 32
        bias = m.offset_bias(z).reshape(4, 5, 128, 64).tanh()[:, :, t, x].numpy()
        shift = bias * 7 * np.array([1, 1, 0, 1, 1])
        pos = shift + t
        expected = np.load(base / "feature_query.npz")
        np.testing.assert_allclose(shift, expected["offsets"], atol=3e-5)
        np.testing.assert_allclose(prob[:, :, 512], expected["time_probabilities"], atol=3e-5)

        def readheads(arr):
            mtx = []
            for h in range(4):
                row = []
                for j, d in enumerate(m.offsets):
                    u = pos[h, j]
                    k = int(np.floor(u))
                    frac = u - k
                    row.append(arr[h, :, k, x + d] * (1 - frac) + arr[h, :, k + 1, x + d] * frac)
                mtx.append(row)
            return np.array(mtx)

        keys = readheads(K)
        values = readheads(V)
        scores = (
            (keys * Q[:, :, t, x][:, None, :]).sum(-1) / np.sqrt(8)
            + bias
            + m.relative_bias.numpy()
        )
        att = np.exp(scores - scores.max(1, keepdims=True))
        att /= att.sum(1, keepdims=True)
        np.testing.assert_allclose(att, expected["attention"], atol=3e-5)
        ctx = (att[:, :, None] * values).sum(1)
        delta = ctx - V[:, :, t, x]
        corr = m.proj.weight[:, :, 0, 0].numpy() @ delta.ravel()
        np.testing.assert_allclose(E[:, t, x] + float(m.gain) * corr, Eout[:, t, x], atol=3e-5)
    relative = m.relative_bias.detach().numpy()
    dots = scores - bias - relative
    sample = pos[0, 4]
    a = int(np.floor(sample))
    kv0 = np.stack((K[0, :, a, x + 8], V[0, :, a, x + 8]))
    kv1 = np.stack((K[0, :, a + 1, x + 8], V[0, :, a + 1, x + 8]))
    kv2 = np.stack((keys[0, 4], values[0, 4]))
    np.testing.assert_allclose((a + 1 - sample) * kv0 + (sample - a) * kv1, kv2, atol=3e-5)
    np.testing.assert_allclose(
        (prob[1:].reshape(2, 256, 8, 128, 8).mean((2, 4))),
        np.load(base / "feature_probabilities.npz")["probabilities"],
        atol=3e-5,
    )
    np.testing.assert_allclose(
        values[0, :, 0], np.load(base / "five_column_example.npz")["sampled_values"], atol=1e-5
    )
    np.testing.assert_allclose((E**2).mean(0) ** 0.5, expected["E2"], atol=3e-5)
    np.testing.assert_allclose(
        shift[0] * 0.16 + 8.8,
        json.loads((base / "Fig2_sample_times.json").read_text())["sample_time_s"],
        atol=2e-5,
    )
    restored = dict(
        bias=bias,
        shift=shift,
        offsets=np.asarray(m.offsets),
        times=pos * 0.16,
        relative=relative,
        dots=dots,
        scores=scores,
        weights=att,
        keys=keys,
        values=values,
        kv0=kv0,
        kv1=kv1,
        kv2=kv2,
        kv_alpha=sample - a,
        context=ctx,
        delta=delta,
        projected=float(m.gain.detach()) * corr,
        centre_values=V[:, :, t, x],
        E2prime=(Eout**2).mean(0) ** 0.5,
        gain=float(m.gain.detach()),
        v_grid=V[:, 0, t - 1 : t + 8, x + 8],
    )
    for name, b in [
        ("bias", bias),
        ("times", pos * 0.16),
        ("probabilities", att),
        ("dots", dots),
        ("relative", relative),
        ("scores", scores),
        ("context", ctx[:, 0]),
        ("subtracted", delta[:, 0]),
    ]:
        print(name, b.round(6))
    print(
        "time agreement",
        abs(shift - expected["offsets"]).max(),
        "attention agreement",
        abs(att - expected["attention"]).max(),
        "probability agreement",
        abs(prob[:, :, 512] - expected["time_probabilities"]).max(),
        "alpha",
        sample - a,
        "V1",
        kv0[1, 0],
        kv1[1, 0],
        kv2[1, 0],
    )
    print("Checkpoint SHA256", digest)
    with np.load(source, allow_pickle=False) as saved:
        assert set(saved.files) == set(restored)
        for key in saved.files:
            np.testing.assert_allclose(
                restored[key], saved[key], rtol=3e-5, atol=3e-5, err_msg=key
            )
    print("PASS: All fields in trace_11707188.npz match the verified training-crop replay.")
    if output:
        with output.open("xb") as f:
            np.savez_compressed(f, **restored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root or unpacked Supplement S2 root",
    )
    parser.add_argument("--output", type=Path, help="Optionally write a fresh trace to a new file")
    args = parser.parse_args()
    verify(args.archive, args.output)
