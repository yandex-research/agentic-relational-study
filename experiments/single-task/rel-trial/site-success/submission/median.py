"""Posterior predictive median for every site. No access to task queries."""
import numpy as np
import pandas as pd


def _sample_median(h,p,w,seed,ns):
    # Draw conditional on the rate being defined, i.e. at least one result.
    # Model events as the nonempty intervals of an auxiliary unit-rate Poisson
    # process. A geometric skip over failures avoids a samples x trials matrix
    # (large research hospitals can have thousands of studies).
    rng=np.random.default_rng(seed)
    bins=(-np.log1p(-h)).cumsum()
    r=-np.log1p(np.expm1(-bins[-1])*rng.random(ns))
    i=np.searchsorted(bins,r)
    total=np.zeros(ns);significant=np.zeros(ns)
    ids=np.arange(ns)
    while len(ids):
        total[ids]+=w[i]
        significant[ids]+=w[i]*(rng.random(len(i))<p[i])
        nx=bins[i]+rng.exponential(size=len(i))
        more=nx<bins[-1]
        ids=ids[more]
        i=np.searchsorted(bins,nx[more])
    return np.median(significant/total)


def site_forecast(links, proba, seed=0, draws=2048, simple=False, details=False):
    # One row per distinct facility x trial. The trial's result is common
    # to all the duplicate links. Duplicates affect the average, not the
    # probability of an eligible result.
    edges=links.join(proba[['h','p']],on='nct_id',how='inner')
    ids=edges.facility_id.to_numpy()
    sites=np.unique(ids)
    def add(x): return np.bincount(ids,weights=x)[sites]
    h=np.clip(edges.h.to_numpy(dtype=np.float64),1e-8,1-1.e-8)
    p=edges.p.to_numpy(dtype=np.float64)
    w=edges.cnt.to_numpy(dtype=np.float64)
    # The great majority of medians are atoms at 0 or 1. Compute these
    # probabilities analytically (an event is absent, a success or a failure).
    def union(a):return -np.expm1(add(np.log1p(-a)))
    any_result=union(h)
    q0=1-union(h*p)/any_result
    q1=1-union(h*(1-p))/any_result
    mid=(q0<.5)&(q1<.5)
    pred=np.select([q0>=.5,q1>=.5],[0.,1.],default=.5)
    if simple:
        pred[mid]=np.where((add(h)/any_result)[mid]>2.5,(add(h*p*w)/add(h*w))[mid],.5)
    elif mid.any():
        # With two equally weighted links and neither endpoint having mass
        # 0.5, the median has to be 0.5.
        need=mid & ((np.bincount(ids)[sites]>2)|(add(w)>2))
        idx=np.flatnonzero(np.isin(ids,sites[need]))
        idx=idx[np.argsort(ids[idx],kind='stable')]
        for k,sub in zip(np.flatnonzero(need),np.split(idx,np.flatnonzero(np.diff(ids[idx]))+1)):
            pred[k]=_sample_median(h[sub],p[sub],w[sub],int(sites[k])+seed,draws)
    out=pd.Series(pred,index=pd.Index(sites,name='facility_id'))
    if details:return pd.DataFrame({'yhat':out,'p0':q0,'p1':q1,'multi':add(h)/any_result,'h':any_result})
    return out
