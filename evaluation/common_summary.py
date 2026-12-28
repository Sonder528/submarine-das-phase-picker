"""Summarize matched local and interval readouts from recording-level native counts."""
import csv,json
from pathlib import Path
import numpy as np

MODELS=("deepsub_scratch","deepsub_imagenet","scratch","pretrained","adapted","standard_tf","same_time","aligned")
READOUTS=("local","interval")
FIELDS=("all_hit10","all_n","weak_P_hit10","weak_P_n","weak_S_hit10","weak_S_n","all_hit50","full_unmatched","annotated_unmatched","weak_P_hit50","weak_S_hit50")
LABELS=dict(deepsub_scratch="DeepSubDAS, scratch",deepsub_imagenet="DeepSubDAS, ImageNet",scratch="PhaseNet-DAS, scratch",
            pretrained="PhaseNet-DAS, released",standard_tf="Two-layer Transformer",adapted="Adapted backbone",same_time="Same-time attention",aligned="Complete picker (aligned E2)")
def pooled(c):
    f=dict(zip(FIELDS,np.moveaxis(c,-1,0)))
    ratios={}
    with np.errstate(divide="ignore",invalid="ignore"):
        for group,keys in [('all',('all',)),('weak',('weak_P','weak_S')),('weak_P',('weak_P',)),('weak_S',('weak_S',))]:
            n=sum(f[k+'_n'] for k in keys)
            for tau in (10,50):
                ratios[f'{group}_R{tau}']=100*sum(f[k+'_hit'+str(tau)] for k in keys)/n
        m,n=f['all_hit50'],f['all_n']
        for prefix,col in [('labelled','annotated_unmatched'),('full','full_unmatched')]:
            ratios[prefix+'_F1']=200*m/(n+m+f[col])
        ratios['labelled_unmatched']=f['annotated_unmatched']
        ratios['full_reports']=m+f['full_unmatched'];ratios['matches50']=m
    return ratios
def summarize(rows,roster):
    cohort={r['record_identifier']:r['source_id'] for r in roster if r['split']=='test'}
    sources=sorted(set(cohort.values()));assert len(cohort)==114 and len(sources)==72
    ids=sorted(cohort);src={s:i for i,s in enumerate(sources)}
    assert not set(sources)&{r['source_id'] for r in roster if r['split']!='test'}
    keyed={(r['model'],r['fit'],r['readout'],r['record']):r for r in rows}
    assert len(keyed)==len(rows)==2*14*114
    fits={m:sorted({r['fit'] for r in rows if r['model']==m}) for m in MODELS}
    result={};draw={};w=np.random.default_rng(20261127).multinomial(72,np.full(72,1/72),size=10_000)
    def interval(values):
        return np.nanpercentile(values,[2.5,97.5]).tolist()
    for m in MODELS:
        assert len(fits[m])==(3 if m in MODELS[:3] else 1)
        totals=np.zeros((len(fits[m]),2,len(sources),len(FIELDS)),np.int64)
        for i,fit in enumerate(fits[m]):
            for j,ro in enumerate(READOUTS):
                for rid in ids:
                    r=keyed[m,fit,ro,rid];assert r['source']==cohort[rid]
                    totals[i,j,src[cohort[rid]]]+=np.array([int(r[k]) for k in FIELDS])
        sums=totals.sum(axis=2)
        assert (sums[:,:,[1,3,5]]==[345157,53585,52530]).all()
        point=pooled(sums)
        boot=pooled(np.einsum('bs,frsk->frbk',w,totals,optimize=True))
        # Earthquake draws are paired. Each draw pools within a fit before averaging fit-level F1.
        obs={k:a.mean(0) for k,a in point.items()};draw[m]={k:a.mean(0) for k,a in boot.items()}
        result[m]=dict(fits=fits[m],totals_by_fit=sums.tolist(),**{ro:{k:float(v[j]) for k,v in obs.items()} for j,ro in enumerate(READOUTS)})
        result[m]['interval_minus_local']={k:[float(v[1]-v[0]),*interval(draw[m][k][1]-draw[m][k][0])] for k,v in obs.items()}
    focal={}
    for m in MODELS[:-1]:
        focal[m]={}
        for k in result[m]['interval']:
            delta=result['aligned']['interval'][k]-result[m]['interval'][k]
            dist=draw['aligned'][k][1]-draw[m][k][1]
            focal[m][k]=[delta,*interval(dist)]
    # Contrast both changes together with the baseline using local maxima.
    combined = {}
    for k, value in result["aligned"]["interval"].items():
        change = value - result["adapted"]["local"][k]
        dist = draw["aligned"][k][1] - draw["adapted"][k][0]
        combined[k] = [change, *interval(dist)]
    return dict(complete_minus_adapted_local=combined, recordings=114,earthquakes=72,fields=list(FIELDS),readout_order=list(READOUTS),models=result,
                full_minus_comparator_under_interval=focal,bootstrap=dict(unit="earthquake",draws=10000,seed=20261127,
                estimand="difference of pooled within-fit metrics averaged over the available fits; conditional on fitted weights"))
def load_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('counts',type=Path);parser.add_argument('roster',type=Path);a=parser.parse_args()
    print(json.dumps(summarize(load_rows(a.counts),load_rows(a.roster)),indent=2,allow_nan=False))
