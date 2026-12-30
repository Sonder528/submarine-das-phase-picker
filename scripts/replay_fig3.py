"""Replay Figure 3 with the archived model, keeping both rules on one probability field."""
from pathlib import Path
import sys, json, hashlib, argparse
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from picker.model import load_picker
from picker.pick_record import all_maxima,logits_streamed
from picker.readout import interval_peaks

DATA=ROOT/'evaluation/data'
file=DATA/('weak_test.npz' if '--test' in sys.argv else 'weak_interval.npz')
archive=np.load(file)
md=json.loads(str(archive['metadata']))
WTS=ROOT/'picker'/('' if md['subset']=='test' else 'development')/md['weight_file']
def stripe(layer):
    """Bound CPU im2col memory. Keep three real halo rows on either side of each convolution."""
    op=layer.forward
    assert layer.kernel_size==(7,7) and layer.padding==(3,3)
    def forward(x):
        n,c,h,w=x.shape
        sy,sx=layer.stride
        oh,ow=(h+sy-1)//sy,(w+sx-1)//sx
        rows=max(8,48_000_000//(c*49*ow))
        if rows>=oh:return op(x)
        dest=x.new_empty(n,layer.out_channels,oh,ow)
        pad=(3+sy-1)//sy
        for y in range(0,oh,rows):
            a=max(0,y-pad); b=min(y+rows,oh)
            r=op(x[:,:,a*sy:(b+pad)*sy,:])
            dest[:,:,y:b,:]=r[:,:,y-a:b-a,:]
        return dest
    layer.forward=forward
def infer(x):
    assert x.shape==(12000,md['channels']) and x.dtype==np.float32 and np.isfinite(x).all()
    x-=np.mean(x,axis=0,keepdims=True)
    x-=np.median(x,axis=1,keepdims=True)
    field=F.pad(torch.from_numpy(x)[None,None], (0,(-x.shape[1])%1024,0,(-x.shape[0])%1024))
    model=load_picker(aligned=True,weights=WTS)
    for layer in model.backbone.modules():
        if isinstance(layer,torch.nn.Conv2d) and layer.kernel_size==(7,7):
            stripe(layer)
    print('Running full-resolution aligned model',flush=True)
    z=logits_streamed(model,field,x.shape,torch.device('cpu'))
    for c in range(0,x.shape[1],256):
        v=torch.from_numpy(z[:,:,c:c+256])
        v.copy_(v.softmax(0))
    return z
def read(z,lab):
    pair=[[],[]]
    for col in range(0,z.shape[2],128):
        for i,ph in enumerate('PS',1):
            u=z[i,:,col:col+128]
            t,c,s=all_maxima(torch.from_numpy(u))
            keep=s>np.float32(.30)
            pair[0].extend(dict(phase=ph,channel=col+j,sample=n,score=v) for n,j,v in zip(t[keep].tolist(),c[keep].tolist(),s[keep].tolist()))
            for j,p in enumerate(u.T):
                pair[1].extend(dict(phase=ph,channel=col+j,sample=int(n),score=float(p[n])) for n in interval_peaks(p))
    for rows,name in zip(pair,['local','interval']):
        archived=archive['all_'+name]
        got=sorted([(' PS'.index(p['phase']),p['channel'],p['sample'],p['score']) for p in rows])
        expected=sorted(map(tuple,archived.tolist()))
        np.testing.assert_array_equal(np.array(got)[:,:3],np.array(expected)[:,:3])
        np.testing.assert_allclose(np.array(got)[:,3],np.array(expected)[:,3],atol=3e-5)
        print('Verified the entire',name,'catalogue:',len(got),'picks')
    return pair
def verify_example(z,lab):
    from check_fig3 import check
    for k,ref in lab.items():
        np.testing.assert_array_equal(ref,archive['ref_'+k])
    lo=md['first_channel']
    np.testing.assert_allclose(z[' PS'.index(md['phase']),:,lo:lo+13],archive['probability'],atol=3e-5)
    if md['subset']!='test':
        gap=np.load(DATA/'weak_gap.npz')
        np.testing.assert_allclose(z[1,:,1159:1172],gap['probability'],atol=3e-5)
        np.testing.assert_array_equal(z[1,:,1159:1172]>.30,gap['probability']>.30)
        print('Verified both weak P crops and the full threshold mask for channels 1159-1171.')
    check(file)
def load(f):
    if f.suffix=='.npz':
        a=np.load(f)
        return a['record'],{k:a[k] for k in a.files if k!='record'}
    import h5py
    with h5py.File(f,'r') as hf:
        g=hf['records/'+md['record_name']]
        return g['record'][:],{s:g['annotations'][s][:] for s in g['annotations']}
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file',type=Path,help='MLSubDAS records_00.hdf5 or, with --test, records_05.hdf5')
    ap.add_argument('--test',action='store_true',help='Replay the extra TERRA example in the evaluation archive')
    ap.add_argument('--save',type=Path,help='Optional path for the full probability field (.npy)')
    args=ap.parse_args()
    torch.set_num_threads(4)
    x,lab=load(args.file)
    print('Input SHA256',hashlib.sha256(x).hexdigest(),list(lab),flush=True)
    assert hashlib.sha256(WTS.read_bytes()).hexdigest()==md['weight_sha256']
    assert hashlib.sha256(x).hexdigest()==md['waveform_sha256']
    channels,p1,p0,_=archive['contrast'].T
    channels=channels.astype(int)
    b=md['strength']['P_0']['safe_prefix_samples']
    t0=np.floor(lab['P_0'][channels]+.5).astype(int)
    np.testing.assert_allclose(p0,np.mean(x[:b,channels].astype(float)**2,axis=0),rtol=1e-10,atol=0)
    energy=[np.mean(x[max(0,t-50):t+51,c].astype(float)**2) for t,c in zip(t0,channels)]
    np.testing.assert_allclose(p1,energy,rtol=1e-10,atol=0)
    print('Recomputed background and signal power on the fixed contrast grid.')
    z=infer(x)
    if args.save is not None:
        with args.save.open('xb') as f:np.save(f,z)
    hits=read(z,lab)
    verify_example(z,lab)
