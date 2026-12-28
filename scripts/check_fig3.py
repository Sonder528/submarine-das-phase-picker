"""Verify exact matched references and peak catalogues in the two weak P examples."""
from pathlib import Path
from collections import defaultdict
import csv,sys,json,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evaluation/data'
sys.path.insert(0,str(ROOT))
from picker.readout import interval_peaks
from picker.pick_record import all_maxima
from evaluation.arrival_metrics import evaluate_record,match_arrivals
def catalogue(a):
    return [dict(channel=int(c),sample=int(t),phase=' PS'[int(ph)],score=float(s)) for ph,c,t,s in a]
def check_gap(a):
    """Two independent 13-channel crops, one weak P curve and one fitted model."""
    gap=np.load(DATA/'weak_gap.npz')
    md=json.loads(str(a['metadata']))
    g=json.loads(str(gap['metadata']))
    for k in ('record','curve','phase','fs','fit','weight_sha256','waveform_sha256','subset'):
        assert md[k]==g[k],k
    assert g['first_channel']==1159 and g['record']=='2023-06-10_EventID_11707305_KKFLS'
    v=gap['probability']
    ref=gap['references'][0]
    np.testing.assert_array_equal(ref,a['ref_P_0'][1159:1172])
    assert v.shape==(12000,13) and ref[0]==820.5
    t,c,h=all_maxima(torch.tensor(v))
    loc=np.stack([t[h>.30].numpy(),c[h>.30].numpy()+1159],axis=1)
    keep=np.array([(k,j+1159) for j in range(13) for k in interval_peaks(v[:,j])])
    for rule,rows in [('local',loc),('interval',keep)]:
        np.testing.assert_array_equal(rows,gap[rule])
        full=a['all_'+rule]
        crop=full[(full[:,0]==1)&(full[:,1]>=1159)&(full[:,1]<=1171)]
        np.testing.assert_array_equal(sorted(rows.tolist()),sorted(crop[:,[2,1]].tolist()))
        np.testing.assert_allclose(v[crop[:,2].astype(int),crop[:,1].astype(int)-1159],crop[:,3],atol=3e-5)
        assert all(len(match_arrivals([r],rows[rows[:,1]==j+1159,0],10))==1 for j,r in enumerate(ref))
    assert len(loc)==14 and len(keep)==13
    assert set(map(tuple,loc))-set(map(tuple,keep))=={(810,1159)}
    assert max(abs(n-ref[c-1159]) for n,c in keep)==7
    assert loc[loc[:,1]==1159,0].tolist()==[810,825] and interval_peaks(v[:,0]).tolist()==[825]
    gaps=[]
    total_runs=0
    for j,col in enumerate(v.T):
        active=np.flatnonzero(col>np.float32(.30))
        runs=np.split(active,np.flatnonzero(np.diff(active)>1)+1)
        total_runs+=len(runs)
        for prev,nxt in zip(runs,runs[1:]):
            gaps.append((1159+j,int(prev[-1]+1),int(nxt[0]-1)))
        if j==0:
            assert [(g[0],g[-1],len(g),g[np.argmax(col[g])]) for g in runs]==[(789,851,63,825),(856,857,2,856)]
            assert np.all(col[852:856]<=.30) and np.all(col[856:858]>.30)
            assert round(float(col[810]),4)==.4214 and round(float(col[825]),4)==.4218
    assert gaps==[(1159,852,855),(1164,853,854),(1165,853,854)] and total_runs==16
    print('Weak P 1159-1171: 16 contiguous active runs, 13 merged intervals. Local picks 14, interval picks 13. Same 13/13 at +/-100 ms.')
    print('Channel 1159: reference 8.205 s. Local peaks 8.10, 8.25 s. Gap 8.52-8.55 s. Both active runs contribute to one maximum at 8.25 s.')

def check(file=DATA/'weak_interval.npz'):
    a=np.load(file)
    meta=json.loads(str(a['metadata']))
    phase=meta['phase'];lo=meta['first_channel']
    labels={k[4:]:a[k] for k in a.files if k.startswith('ref_')}
    lookup=defaultdict(list)
    for name,v in sorted(labels.items()):
        for j in np.flatnonzero(np.isfinite(v)&(v>=0)&(v<12000)):
            lookup[name[0],int(j)].append((name,v[j]))
    ids={}; reports={};metrics={}
    for method in ['local','interval']:
        cat=catalogue(a['all_'+method])
        by=defaultdict(list)
        for p in cat:
            by[p['phase'],p['channel']].append(p['sample'])
        reports[method]=by
        for tol in (10,50):
            res,st=evaluate_record(labels,cat,shape=(12000,meta['channels']),cutoff=.3,tolerance_samples=tol)
            found=set()
            for (ph,c),gt in lookup.items():
                for j,_ in match_arrivals([r for _,r in gt],by[ph,c],tol):
                    found.add((gt[j][0],c))
            assert len(found)==res['all_predictions']['tp']
            ids[method,tol]=found
            metrics[method+str(tol)]=[len(found),st.count('unmatched_annotated_phase_channel'),res['all_predictions']['fp']]
    assert metrics==meta['metrics']
    print('Whole-record [matched, unmatched on labelled channels, all unmatched]',metrics)
    test=meta['subset']=='test'
    assert ids['local',10]==ids['interval',10] and len(ids['local',10])==(438 if test else 5683)
    assert ids['interval',50]<=ids['local',50]
    assert len(ids['local',50]-ids['interval',50])==(0 if test else 4)
    curve=meta['curve']
    assert curve=='P_0' and meta['strength'][curve]['safe_prefix_samples']>=256
    c=np.flatnonzero(np.isfinite(labels[curve]))
    index=c[np.linspace(0,len(c)-1,min(64,len(c)),dtype=int)]
    rows=a['contrast']
    np.testing.assert_array_equal(index,rows[:,0])
    ratios=10*np.log10(np.maximum(rows[:,1],1e-20)/np.maximum(rows[:,2],1e-20))
    np.testing.assert_allclose(rows[:,3],ratios,atol=1e-8)
    contrast=float(np.median(ratios))
    with (DATA/'weak_training_contrast.csv').open() as f:
        training=list(csv.DictReader(f))
    with (DATA/'recordings.csv').open() as f:
        train_ids={r['record_identifier'] for r in csv.DictReader(f) if r['split']=='train'}
    assert len(train_ids)==414 and {r['record'] for r in training}==train_ids
    for ph in 'PS':
        values=[float(r['contrast_db']) for r in training if r['curve'].startswith(ph) and r['contrast_db']]
        quantiles=np.quantile(values,[1/3,2/3],method='linear')
        np.testing.assert_allclose(quantiles,meta['rule'][ph],rtol=0,atol=1e-10)
    cutoff=meta['rule']['P'][0]
    assert abs(contrast-meta['strength'][curve]['contrast_db'])<1e-8
    assert abs(cutoff+4.332808328662595)<1e-9 and contrast<cutoff
    print('Weak P',meta['record'],'curve median',round(contrast,6),'dB, training cutoff',round(cutoff,6),'dB')
    for rule in ['local','interval']:
        assert sum(r==curve for r,c in ids[rule,10])==(342 if test else 3587)
    assert np.isfinite(labels[curve]).sum()==(1061 if test else 7004)
    for key,pp in reports['interval'].items():
        assert set(pp)<=set(reports['local'][key])
    if meta['subset']=='test':
        with (DATA/'shared_readout_counts.csv').open() as f:
            src={r['readout']:r for r in csv.DictReader(f) if r['model']=='aligned' and r['record']==meta['record']}
        for rule in ['local','interval']:
            assert metrics[rule+'10'][0]==int(src[rule]['all_hit10'])
            assert metrics[rule+'50']==[int(src[rule][k]) for k in ('all_hit50','annotated_unmatched','full_unmatched')]
    else:
        with (DATA/'development_record_counts.csv').open() as f:
            src={r['method']:r for r in csv.DictReader(f) if r['record']==meta['record'] and str(meta['fit'])==r['seed']}
        for rule,tag in [('local','ALIGNED'),('interval','EPISODE_APEX')]:
            assert metrics[rule+'50']==[int(src[tag][k]) for k in ('tp50','known_unmatched','all_unmatched')]
    probs=a['probability']
    assert probs.shape==(12000,13)
    t,c,score=all_maxima(torch.tensor(probs))
    mask=score>.30
    loc=np.stack([t[mask].numpy(),c[mask].numpy()+lo],axis=1)
    np.testing.assert_array_equal(a['local'],loc)
    np.testing.assert_array_equal(a['references'],np.stack([labels[k][lo:lo+13] for k in sorted(labels) if k.startswith(phase+'_')]))
    assert len(loc)>13
    for j,p in enumerate(probs.T):
        key=(phase,lo+j)
        (name,ref),=lookup[key]
        local=loc[loc[:,1]==lo+j,0]
        kept=interval_peaks(p)
        assert local.tolist()==sorted(reports['local'][key])
        assert kept.tolist()==sorted(reports['interval'][key])
        assert (name,lo+j) in ids['local',10] and len(kept)==1 and abs(kept[0]-ref)<=10

    np.testing.assert_array_equal(a['interval'],np.array([(t,j+lo) for j,p in enumerate(probs.T) for t in interval_peaks(p)]))
    removed=set(map(tuple,loc))-set(map(tuple,a['interval']))
    assert len(removed)==(2 if test else 6)
    deltas=[(int(t)-labels[curve][c])*10 for t,c in removed]
    errors=[(int(t)-labels[curve][c])*10 for t,c in a['interval']]
    assert max(map(abs,errors))==(80 if test else 60)
    if test:
        assert all(abs(d)<=100 for d in deltas)
    else:
        assert min(deltas)==-210 and max(deltas)==-170
    for t,c in removed:
        v=probs[:,c-lo]
        active=np.flatnonzero(v>np.float32(.3))
        group=next(x for x in np.split(active,np.flatnonzero(np.diff(active)>11)+1) if t in x)
        assert reports['interval'][phase,c][0] in group
    if not test:check_gap(a)
    print('Identical matched reference IDs at ±0.1 s across the whole record.')
    print('Channels',lo,'to',lo+12,'13/13 strict with both rules. Picks',len(loc),'to 13. Removed residuals (ms)',sorted(map(float,deltas)))
if __name__=='__main__':
    check()
    check(DATA/'weak_test.npz')
