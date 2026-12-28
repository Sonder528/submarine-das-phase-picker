"""Verify the complete test event, catalogues and example selection against the paper archives."""
import csv,hashlib,io,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evaluation/data'
sys.path.insert(0,str(ROOT))
from evaluation.arrival_metrics import evaluate_record

def rows(name):
    with (DATA/name).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def event_data(phase):
    m=defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    for r in rows('shared_readout_counts.csv'):
        if r['model'] not in ('aligned','adapted') or r['readout']!='interval':
            continue
        m[r['source']][int(r['model']=='aligned')]+=[int(r[f'weak_{phase}_hit10']),int(r[f'weak_{phase}_n'])]
    assert len(m)==72 and all(v[0,1]==v[1,1] for v in m.values())
    return {k:(int(a[0,0]),int(a[1,0]),int(a[0,1])) for k,a in m.items() if a[0,1]}

def load_case(verbose=False):
    events=event_data('S')
    assert len(events)==34 and np.array_equal(np.sum(list(events.values()),axis=0),[22951,23377,52530])
    assert max(events,key=lambda k:events[k][1]-events[k][0])=='11732373'
    assert events['11732373']==(1682,1823,2723)
    records=rows('recordings.csv')
    train={r['record_identifier'] for r in records if r['split']=='train'}
    contrast=rows('weak_training_contrast.csv')
    assert len(train)==414 and {r['record'] for r in contrast}==train
    cutoff=np.quantile([float(r['contrast_db']) for r in contrast if r['curve'].startswith('S_') and r['contrast_db']],1/3)
    fits={r['model']:r['sha256'] for r in rows('shared_readout_fits.csv')}
    counts=rows('shared_readout_counts.csv')
    result={}
    archive=np.load(DATA/'test_weakS_11732373.npz',allow_pickle=False)
    for key,expected in [('KKFLS',(1945,1187,1285,113,15,3370,3576,132,162)),
                         ('TERRA',(778,495,538,45,2,1222,1364,82,117))]:
        md=json.loads(str(archive[key+'_metadata']))
        rid=md['record']
        row,=[r for r in records if r['record_identifier']==rid]
        assert row['split']==md['split']=='test' and row['source_id']=='11732373' and row['record_name']==md['name']
        assert float(row['sampling_rate_hz'])==md['sampling_rate_hz']==100.0
        assert float(row['channel_spacing_m'])==md['spacing_m']==9.57
        gt=archive[key+'_S_0']
        idx=np.flatnonzero(np.isfinite(gt))
        assert int(row['S_labels'])==len(idx) and int(row['P_labels'])==0
        grid,pow_sig,pow_bg,db=archive[key+'_contrast'].T
        assert np.array_equal(grid,idx[np.linspace(0,len(idx)-1,64,dtype=int)])
        np.testing.assert_allclose(db,10*np.log10(np.maximum(pow_sig,1e-20)/np.maximum(pow_bg,1e-20)),atol=1e-8)
        assert abs(np.median(db)-md['contrast']['contrast_db'])<1e-8 and np.median(db)<cutoff
        assert abs(cutoff-md['cutoff_S_db'])<1e-10
        residuals=[]
        for model in ['adapted','aligned']:
            buf=archive[key+'_'+model+'_archive'].tobytes()
            assert hashlib.sha256(buf).hexdigest()==md[model]['catalogue_sha256']
            assert md[model]['checkpoint_sha256']==fits[model]
            z=np.load(io.BytesIO(buf),allow_pickle=False)
            r,=[v for v in counts if v['record']==rid and v['readout']=='interval' and v['model']==model]
            mask=(z['phase']==2)&np.isin(z['channel'],idx)
            assert np.array_equal(z['channel'][mask],idx) and (z['score']>np.float32(.30)).all()
            diff=z['sample'][mask]-gt[idx]
            residuals.append(diff)
            predictions=[dict(phase=' PS'[int(p)],channel=int(c),sample=int(t),score=float(v))
                         for p,c,t,v in zip(z['phase'],z['channel'],z['sample'],z['score'])]
            for tol in [10,50]:
                ev,_=evaluate_record({'S_0':gt},predictions,shape=tuple(md['shape']),cutoff=.30,tolerance_samples=tol)
                tp=ev['all_predictions']['tp']
                assert tp==(np.abs(diff)<=tol).sum()==int(r['weak_S_hit'+str(tol)])==int(r['all_hit'+str(tol)])
            assert tp==len(idx) and int(r['annotated_unmatched'])==0
        base,aligned=np.array(residuals)
        prior,after=np.abs(base)<=10,np.abs(aligned)<=10
        runs=np.split(np.arange(len(idx)),np.flatnonzero(np.diff(idx)>1)+1)
        picked=max(runs,key=lambda u:int(after[u].sum())-int(prior[u].sum()))
        ch=idx[picked]
        stats=(len(idx),prior.sum(),after.sum(),sum(after&~prior),sum(prior&~after),
               ch[0],ch[-1],prior[picked].sum(),after[picked].sum())
        assert stats==expected,stats
        assert np.all(base[picked][after[picked] & ~prior[picked]] < -10)
        t0,t1,c0,c1=md['window']
        wave=archive[key+'_waveform']
        assert c0==ch[0] and c1-1==ch[-1] and wave.shape==(t1-t0,c1-c0)
        assert hashlib.sha256(wave.tobytes()).hexdigest()==md['wave_sha256']
        result[key]=(md,wave,gt[ch],base[picked],aligned[picked])
        if verbose:
            print(key,md['name'],'contrast %.4f dB (cutoff %.4f)'%(np.median(db),cutoff),
                  'n, before, after, gained, lost, first, last, section before, after:',*[int(v) for v in stats])
    archive.close()
    return result

if __name__=='__main__':
    load_case(True)
