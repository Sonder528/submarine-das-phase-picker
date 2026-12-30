"""Verify the native and resampled feature series for Fig. 2b using a fitted CPU model."""
import argparse
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import torch

DATA = Path(__file__).resolve().parent / "data"


def measure(weights_dir):
    sys.path.insert(0, str(weights_dir.resolve()))
    from model import load_picker, sample_in_time

    torch.set_num_threads(2)
    net = load_picker(aligned=True)
    module = net.backbone.encoder12.alignment
    captured = {}
    def save_field(layer, inputs):
        captured["field"] = inputs[0]
    hook = module.register_forward_pre_hook(save_field)
    with torch.inference_mode(), np.load(DATA/"feature_input.npz") as inp, np.load(DATA/"feature_query.npz") as prior:
        input_tensor=torch.from_numpy(inp["preprocessed"])[None,None]
        channel=int(inp["channel"])-int(inp["crop_origin"][1])
        reference=float(inp["reference_time"])-int(inp["crop_origin"][0])
        phase=net({"data":input_tensor})["phase"].softmax(1)[0,1,:,channel].numpy()
        hook.remove()
        f = captured["field"]
        _, _, nt, nx = f.shape
        cfg = json.loads(str(prior["metadata"]))
        centre, column = cfg["grid_query"]
        rows = torch.arange(centre-9,centre+10)
        normalized = module.norm(f.permute(0,2,3,1)).permute(0,3,1,2).contiguous()
        q,k = [a.reshape(1,4,8,nt,nx) for a in module.qk(normalized).chunk(2,dim=1)]
        v = module.value(f).reshape_as(k)
        bias = module.offset_bias(normalized).reshape(1,4,5,nt,nx).float().tanh()
        delta = 7*bias*module.center_shift_mask
        out = {"query_rows": rows.numpy(), "query_time_s":rows.numpy()*cfg["feature_step_seconds"]}
        for mode, displacement in (("native", torch.zeros_like(delta)), ("learned",delta)):
            components,logits,positions=[],[],[]
            for j,dx in enumerate(module.offsets):
                key,valid = sample_in_time(k,displacement[:,:,j],dx)
                val,_ = sample_in_time(v,displacement[:,:,j],dx)
                assert valid[0,0,rows,column].all()
                pos=rows.float()+displacement[0,0,j,rows,column]
                # Independent interpolation on the native values of the actual fibre column.
                series=v[0,0,0,:,column+dx].numpy()
                expected=np.interp(pos.numpy(),np.arange(nt),series)
                np.testing.assert_allclose(expected,val[0,0,0,rows,column].numpy(),atol=3e-6)
                score=(q*key).sum(2)/sqrt(8.)
                score=score+bias[:,:,j]+module.relative_bias[:,j][None,:,None,None]
                components.append(val[0,0,0,rows,column])
                logits.append(score[0,0,rows,column])
                positions.append(pos)
            values=torch.stack(components)
            weights=torch.stack(logits).softmax(0)
            out[mode+"_values"]=values.numpy()
            out[mode+"_weights"]=weights.numpy()
            out[mode+"_times"]=torch.stack(positions).numpy()*cfg["feature_step_seconds"]
            out[mode+"_context"]=(values*weights).sum(0).numpy()
        check=9
        np.testing.assert_allclose(out["learned_weights"][:,check],prior["attention"][0],rtol=1e-5,atol=1e-5)
        with np.load(DATA/"five_column_example.npz") as z:
            np.testing.assert_allclose(out["learned_values"][:,check],z["sampled_values"],rtol=2e-5,atol=3e-6)
            np.testing.assert_allclose(out["native_values"][:,check],z["value_traces"][:,18],rtol=2e-5,atol=3e-6)
            np.testing.assert_allclose(out["learned_context"][check]-z["centre_value"],sum(z["contributions"]),atol=3e-6)
        np.testing.assert_allclose(out["learned_values"][2],out["native_values"][2],atol=1e-7)
        np.testing.assert_allclose(out["learned_times"][2],out["query_time_s"],atol=2e-6)
        assert np.max(np.ptp(out["learned_times"]-out["native_times"],axis=1))>.1
        # Compare original P reports around the released reference on this same training crop.
        backbone=load_picker(aligned=False)
        before=backbone({"data":input_tensor})["phase"].softmax(1)[0,1,:,channel].numpy()
        samples=[];scores=[]
        for curve in (before,phase):
            neighbourhood=np.flatnonzero(abs(np.arange(len(curve))-reference)<=50)
            peers=[j for j in neighbourhood if curve[j]>.30 and np.argmax(curve[j-10:j+11])==10]
            assert len(peers)==1
            samples.append(peers[0]);scores.append(curve[peers[0]])
        out["paired_P_samples"]=np.asarray(samples)
        out["paired_P_scores"]=np.asarray(scores)
        return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_directory",type=Path)
    parser.add_argument("--export",action="store_true",help="Create the plotted source array before verification.")
    args=parser.parse_args()
    extracted=measure(args.weights_directory)
    dest=DATA/"feature_readout.npz"
    if args.export:np.savez_compressed(dest,**extracted)
    with np.load(dest) as archived:
        assert set(archived.files)==set(extracted)
        for key,arr in extracted.items():np.testing.assert_allclose(archived[key],arr,rtol=2e-5,atol=3e-6)
    for key in ("native_context","learned_context","native_weights","learned_weights"):
        print(key,extracted[key][...,9])
    print("Paired P reports",extracted["paired_P_samples"],extracted["paired_P_scores"])
    print("Verified every native and learned read on 19 E2 query times, all five columns, and the two head contexts.")
