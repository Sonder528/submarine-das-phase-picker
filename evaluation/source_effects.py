"""Recompute the sampling controls, phase-specific source effects and readout costs from archived integers."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/"data"

def read(name):
    with (DATA/name).open(newline="") as stream:
        return list(csv.DictReader(stream))

def main(output):
    rows=read("development_record_counts.csv")
    sampling=read("sampling_control_counts.csv")
    drawspec=json.loads((DATA/"sampling_intervals.json").read_text())
    fits=sorted({r["seed"] for r in rows})
    sources=sorted({r["source"] for r in rows})
    lookup={(r["seed"],r["record"],r["method"]):r for r in rows+sampling}
    assert len(rows)==864 and len(sampling)==432 and len(lookup)==1296
    assert len(sources)==44 and len(fits)==3
    source_id={s:i for i,s in enumerate(sources)}
    arms=["ALIGNED","SAME_TIME","LOCAL_DEFORMABLE_2D"]
    nums=np.zeros((44,3,3,2),dtype="int64")
    w_p=defaultdict(lambda:np.zeros((3,2),dtype="int64"))
    cables=defaultdict(set)
    burden=np.zeros((44,3,2,3),dtype="int64")
    for r in rows:
        if r["method"]!="ALIGNED":
            continue
        key=r["record"]; sid=r["source"]; seed=r["seed"]; i=source_id[sid];j=fits.index(seed)
        native=lookup[seed,key,"CNN"]
        if int(r["weak_P_gt"]):
            w_p[sid][j]+=int(r["weak_P_gt"]),int(r["weak_P_hit"])-int(native["weak_P_hit"])
            cables[sid].add(r["cable"])
        for k,arm in enumerate(arms):
            z=lookup[seed,key,arm]
            assert z["source"]==sid
            for phase in "PS":
                n=int(r[f"weak_{phase}_gt"])
                if not n: continue
                assert n==int(z[f"weak_{phase}_gt"] if k==0 else z[f"{phase}_gt"])
                h=int(z[f"weak_{phase}_hit"] if k==0 else z[f"{phase}_tp10"])
                nums[i,j,k]+=(h,n)
        for k,arm in enumerate(["ALIGNED","EPISODE_APEX"]):
            z=lookup[seed,key,arm]
            burden[i,j,k]+=[int(z[n]) for n in ("known_unmatched","tp50","gt")]
    for k,name,rng in [(1,"aligned_minus_same_time",20261118),(2,"aligned_minus_two_dimensional",20261126)]:
        weights=np.random.default_rng(rng).multinomial(44,np.full(44,1/44),size=10000)
        counts=(weights@nums.reshape(44,-1)).reshape(10000,3,3,2)
        means=(counts[...,0]/counts[...,1]).mean(axis=1)
        ci=np.quantile(means[:,0]-means[:,k],[.025,.975])
        np.testing.assert_allclose(ci,drawspec[name],atol=1e-12,rtol=0)
        print(name,"95% interval in percentage points",*(100*ci))
    pooled=nums.sum(axis=0)
    np.testing.assert_array_equal(pooled[:,:,1],np.full((3,3),32837))
    output.mkdir(parents=True,exist_ok=True)
    table=[r'\begin{tabular}{@{}llrrrrr@{}}',r'\toprule',
           r'Earthquake & Cable & References & Fit 1 & Fit 2 & Fit 3 & Mean change (pp) \\',r'\midrule']
    summary = [r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
               r'Earthquake & Cable & Weak P references & Range of count changes & Mean recall change (pp)\\',
               r'\midrule']
    for sid,(n,delta) in sorted((k,v.T) for k,v in w_p.items()):
        assert (n==n[0]).all() and len(cables[sid])==1
        pieces=[sid,next(iter(cables[sid])),f"{n[0]:,}",*(f"\u0024{x:+d}\u0024" for x in delta),
                f"\u0024{100*delta.mean()/n[0]:+.2f}\u0024"]
        table.append(" & ".join(pieces)+r" \\")
        span = f"${delta.min():+d}$ to ${delta.max():+d}$"
        summary.append(" & ".join([*pieces[:3], span, pieces[-1]]) + r"\\")
    summary.extend([r'\bottomrule', r'\end{tabular}'])
    (output / 'sources_aggregated.tex').write_text("\n".join(summary) + "\n")
    table+= [r'\bottomrule',r'\end{tabular}']
    (output/"tab_sources.tex").write_text("\n".join(table)+"\n")
    for sid,v in w_p.items():
        assert v[:,1].mean()>0
    total=np.sum(list(w_p.values()),axis=0)
    print("Weak P changes by fit (pp)",100*total[:,1]/total[:,0])
    diff=burden[:,:,0]-burden[:,:,1];net=diff[:,:,0].sum(axis=1)
    assert (net>0).sum()==29 and (net==0).sum()==15
    largest=np.argmax(net); assert sources[largest]=="11733356"
    print("Largest-source share",net[largest]/net.sum(),"Remaining-source reduction",
          (np.delete(diff[:,:,0],largest,axis=0).sum(axis=0)/np.delete(burden[:,:,0,0],largest,axis=0).sum(axis=0)).mean())
    print("Mean labelled unmatched reduction / wide matches lost",diff.sum(axis=0).mean(axis=0)[:2])
    assert np.all(burden[:,:,0,2].sum(axis=0)==304579)
    with (output/"source_readout_counts.csv").open("w",newline="") as out:
        w=csv.writer(out);w.writerow(["earthquake","fit","aligned_unmatched","interval_unmatched","aligned_matches","interval_matches","references"])
        for i,sid in enumerate(sources):
            for j,fit in enumerate(fits):
                a,b=burden[i,j]
                w.writerow([sid,fit,a[0],b[0],a[1],b[1],a[2]])

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args().out)
