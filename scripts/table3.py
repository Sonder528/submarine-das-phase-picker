"""Calculate the six rows of Table 3 independently from per-record validation counts."""
from collections import defaultdict
import csv,json
from pathlib import Path
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'evaluation/data'
def paired_changes():
    with (DATA/'development_record_counts.csv').open() as file:
        rows=list(csv.DictReader(file))
    fits=sorted({r['seed'] for r in rows})
    assert len(fits)==3
    rates=np.array(json.loads((DATA/'factorial_development.json').read_text())['scope']['all']['rates'])
    out=[]
    for j,(phase,key) in enumerate([('P','weak_P'),('S','weak_S'),('P+S','weak')]):
        for a,b,rule,ix in [('CNN','ALIGNED','Local peak selection',0),('CNN_EPISODE_APEX','EPISODE_APEX','Interval peak selection',2)]:
            vals=[]
            for i,fit in enumerate(fits):
                terms=[]
                for method in [a,b]:
                    group=[r for r in rows if r['seed']==fit and r['method']==method]
                    assert len(group)==72
                    terms.append([sum(int(r[key+'_'+col]) for r in group) for col in ('hit','gt')])
                assert terms[0][1]==terms[1][1]
                vals.append(100*(terms[1][0]-terms[0][0])/terms[0][1])
            col=[1,2,0][j]
            np.testing.assert_allclose(vals,100*(rates[:,ix+1,col]-rates[:,ix,col]),atol=1e-9)
            out.append((phase,rule,*vals,float(np.mean(vals))))
    return out

if __name__=='__main__':
    for p,rule,*v in paired_changes():
        print(p,rule,*(f'{q:+.2f}' for q in v))
