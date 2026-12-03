"""Read one public MLSubDAS HDF5 record and emit the two fixed catalogues on native channels.

Input accepts the original /records/<record_name>/record dataset. Full-record evaluation uses
float32, all native channels, the complete backbone and a blocked linear upsampling head.
The optional original GPU implementation streamed the independent normalization columns to
limit memory. This portable driver uses the upstream full-array normalization.
"""
import argparse
from pathlib import Path
import numpy as np

def all_maxima(probability, kernel=21):
    """Uncapped upstream two-pool peak rule, on T x channel probabilities."""
    import torch
    import torch.nn.functional as F
    nt, nx = probability.shape
    p = probability[None, None]
    maximum = F.max_pool2d(p, (kernel, 1), stride=1, padding=(kernel // 2, 0))
    keep = (maximum == p)
    position = torch.arange(nt, 0, -1, device=p.device, dtype=torch.float32)[None, None, :, None]
    first = F.max_pool2d(keep.float() * position, (kernel, 1), stride=1, padding=(kernel // 2, 0))
    keep = (keep & (first == position))[0, 0]
    t, c = torch.where(keep)
    return t, c, probability[t, c]

def logits_streamed(model, value, shape, device):
    import numpy as np
    import torch
    import torch.nn.functional as F
    up = model.backbone.output_upsample
    assert up.scale_factor == (4.0, 4.0) and up.mode == 'bilinear' and up.align_corners is False
    assert model.backbone.add_polarity is False and model.backbone.add_event is False
    assert model.classifier.layers.kernel_size == (7, 7)
    assert model.classifier.layers.padding == (3, 3)
    assert not model.training
    with torch.inference_mode():
        model.backbone.output_upsample = torch.nn.Identity()
        try:
            low = model.backbone(value.to(device))['phase']
        finally:
            model.backbone.output_upsample = up
        nt, nx = shape
        assert low.shape[-2] * 4 >= nt and low.shape[-1] * 4 >= nx
        out = np.empty((3, nt, nx), dtype=np.float32)
        for y0 in range(0, nt, 512):
            y1 = min(nt, y0 + 512)
            a0 = max(0, y0 // 4 - 2)
            a1 = min(low.shape[-2], (y1 + 3) // 4 + 2)
            for x0 in range(0, nx, 512):
                x1 = min(nx, x0 + 512)
                b0 = max(0, x0 // 4 - 2)
                b1 = min(low.shape[-1], (x1 + 3) // 4 + 2)
                u = F.interpolate(low[:, :, a0:a1, b0:b1], scale_factor=4,
                                  mode='bilinear', align_corners=False)
                z = model.classifier.layers(u)[0]
                out[:, y0:y1, x0:x1] = z[:, y0-4*a0:y1-4*a0, x0-4*b0:x1-4*b0].cpu().numpy()
        return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5",type=Path)
    parser.add_argument("record",help="Key under /records")
    parser.add_argument("output",type=Path,help="New .npz catalogue file")
    parser.add_argument("--weights",required=True,type=Path)
    parser.add_argument("--encoder",choices=["backbone","aligned"],required=True)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    if args.output.exists() or args.output.suffix!=".npz":
        parser.error("Choose a new .npz file for the output")
    import h5py
    import torch
    import torch.nn.functional as F
    if __package__:
        from .model import load_picker
        from .readout import interval_peaks
    else:
        from model import load_picker
        from readout import interval_peaks
    with h5py.File(args.hdf5) as f:
        x=f["records"][args.record]["record"][()]
    if x.ndim!=2 or 0 in x.shape or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite float32 native time-by-channel array")
    shape=x.shape
    x-=np.mean(x,axis=0,keepdims=True)
    x-=np.median(x,axis=1,keepdims=True)
    # The upstream moving normalizer reflects 1,024 samples at each time edge.
    block = 1024
    padded_time = max(2 * block, ((shape[0] + block - 1) // block) * block)
    field = F.pad(torch.from_numpy(x)[None, None],
                  (0, (-shape[1]) % block, 0, padded_time - shape[0]))
    dev=torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=load_picker(aligned=args.encoder=="aligned",weights=args.weights).to(dev)
    logits=logits_streamed(model,field,shape,dev)
    dtype=[("phase","u1"),("channel","i4"),("sample","i4"),("score","f4")]
    data={"local":[],"interval":[]}
    def save_picks(arm,phase,channels,times,scores):
        rows=np.empty(len(times),dtype=dtype)
        rows["phase"]=phase;rows["channel"]=channels;rows["sample"]=times;rows["score"]=scores
        data[arm].append(rows)
    for start in range(0,shape[1],256):
        prob=torch.softmax(torch.from_numpy(logits[:,:,start:start+256]).to(dev),dim=0)
        for phase in (1,2):
            scores=prob[phase]
            times,channels,heights=all_maxima(scores)
            active=heights>np.float32(.30)
            save_picks("local",phase,channels[active].cpu().numpy()+start,times[active].cpu().numpy(),heights[active].cpu().numpy())
            scores=scores.cpu().numpy()
            for j,series in enumerate(scores.T):
                kept=interval_peaks(series)
                if len(kept): save_picks("interval",phase,start+j,kept,series[kept])
    result={}
    for arm,parts in data.items():
        a=np.concatenate(parts) if parts else np.empty(0,dtype=dtype)
        result[arm]=np.sort(a,order=["phase","channel","sample"])
    np.savez_compressed(args.output,**result)

if __name__=="__main__":
    main()
