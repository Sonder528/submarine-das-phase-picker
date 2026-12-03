"""Recalculate the source-bootstrap statistics from the public per-record counts."""
import numpy as np


def verify_intervals(records,result):
    sources=sorted({row["source"] for row in records})
    seeds=result["seeds"];arms=result["arms"];columns=result["columns"];metrics=result["metrics"]
    by_event=np.zeros((len(sources),len(seeds),len(arms),len(columns)),dtype=np.int64)
    for row in records:
        index=(sources.index(row["source"]),seeds.index(int(row["seed"])),arms.index(row["method"]))
        by_event[index]+=np.array([int(row[col]) for col in columns])
    n=len(sources)
    weights=np.random.default_rng(20261128).multinomial(n,np.full(n,1/n),size=10000)
    resampled=np.einsum("ij,j...->i...",weights,by_event,optimize=True)
    def scores(counts):
        d=dict(zip(columns,np.moveaxis(counts,-1,0)))
        matched=d["tp50"];gt=d["gt"]
        with np.errstate(divide="ignore",invalid="ignore"):
            rates={"weak_R10":d["weak_hit"]/d["weak_gt"],"weak_P_R10":d["weak_P_hit"]/d["weak_P_gt"],
                   "weak_S_R10":d["weak_S_hit"]/d["weak_S_gt"],"overall_R50":matched/gt,
                   "all_F1_R50":2*matched/(gt+matched+d["all_unmatched"]),
                   "known_F1_R50":2*matched/(gt+matched+d["known_unmatched"])}
        for k in ("all_unmatched","known_unmatched","prefix"):
            rates[k]=d[k]
        return np.stack([rates[k] for k in metrics],axis=-1)
    boot=scores(resampled)
    event_point=scores(by_event.sum(0))
    def check(raw,point,archived):
        trial=raw.mean(axis=1);valid=trial[np.isfinite(trial)]
        assert len(valid)==archived["valid_resamples"]
        np.testing.assert_allclose(point,archived["by_seed"],atol=2e-11,rtol=1e-12)
        np.testing.assert_allclose(point.mean(),archived["mean"],atol=2e-11,rtol=1e-12)
        np.testing.assert_allclose(np.quantile(valid,[.025,.975]),archived["ci95"],atol=2e-10,rtol=1e-12)
    for name,effects in result["contrasts"].items():
        a,b=[arms.index(k) for k in name.split(" vs ")]
        diff=boot[:,:,a]-boot[:,:,b]
        base=event_point[:,a]-event_point[:,b]
        for j,k in enumerate(metrics):
            check(diff[:,:,j],base[:,j],effects[k])
        c=metrics.index("known_unmatched")
        check(1-boot[:,:,a,c]/boot[:,:,b,c],1-event_point[:,a,c]/event_point[:,b,c],effects["marked_reduction"])
    diff=(boot[:,:,3]-boot[:,:,1])-(boot[:,:,2]-boot[:,:,0])
    base=(event_point[:,3]-event_point[:,1])-(event_point[:,2]-event_point[:,0])
    for j,k in enumerate(metrics):
        check(diff[:,:,j],base[:,j],result["additive_interactions"][k])
