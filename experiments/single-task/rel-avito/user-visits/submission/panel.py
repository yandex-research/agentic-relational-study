"""Rolling examples with as-of features, plus supervision for shorter horizons.

The raw task is a range join, not a Cartesian product with all users.  We make
its labels from historical VisitStream rows. This file doesn't use query data.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from events import DAY, CUTOFF, future
from profiles import Profiles
from context import static, group_features, calendar

HORIZONS = (1, 2, 4)
# The logging/sampling regime changes on May 12 (see README).
CHANGE = 17


def search_followup(log, n, k, end):
    """Label-side search counts before / after the first two distinct visits.

    This is used to integrate out possible earlier stopping points in the
    historical log. Counts refer to user events, never to the query table.
    """
    u,t,kind,ad = log[:, :4].T
    start = k*DAY
    mv = (kind==0)&(t>start)&(t<=min(k+4,end)*DAY)
    uu, tt, aa = u[mv], t[mv], ad[mv]
    t1 = np.full(n,1000*DAY,dtype=np.int32)
    t2 = t1.copy()
    if len(uu):
        first = np.r_[True,uu[1:]!=uu[:-1]]
        t1[uu[first]] = tt[first]
        ok = aa>=0
        uid, adv, tv = uu[ok],aa[ok],tt[ok]
        if len(uid):
            v0 = np.r_[True,uid[1:]!=uid[:-1]]
            ad0 = np.full(n,-1,np.int32)
            ad0[uid[v0]] = adv[v0]
            other = adv!=ad0[uid]
            np.minimum.at(t2,uid[other],tv[other])
    ms = (kind==1)&(t>start-2*DAY)&(t<=end*DAY)
    u,t = u[ms], t[ms]
    def count(mask):return np.bincount(u[mask],minlength=n).astype(np.int32)
    out = {'past_s':count(t<=start)}
    for h in HORIZONS:
        if k+h>end:continue
        until = (k+h)*DAY
        before = (t>start)&(t<=until)
        out[f'k{h}'] = count(before)
        out[f'k1_{h}'] = count(before & (t>=t1[u]))
        out[f'k2_{h}'] = count(before & (t>=t2[u]))
        for r in [2,4]:
            if k+h+r<=end:
                out[f'post{h}_{r}'] = count((t>until)&(t<=until+r*DAY))
    return pd.DataFrame(out)


def warm_targets(meta, freeze, lag=.8, extra=1., threshold_weight=.20,
                 recent=1., include_sim=True, short_weight=.8):
    """Multi-task outputs, mask/importance for each and index of each head."""
    ys, ws, heads = [], [], {}
    def put(key, y, w):
        heads[key]=len(ys)
        ys.append(y)
        ws.append(w)
    dates = meta.cut.values
    for h in HORIZONS:
        n = meta['n'+str(h)].values
        a = meta['ads'+str(h)].values
        ns = meta['nsess'+str(h)].values
        span = meta['span'+str(h)].values
        eligible = (n>0)&(dates+h<=freeze)
        wt = eligible*(1. if h==4 else short_weight)
        wt = wt*np.where(dates+h>CHANGE,recent,1.)
        put((h,'obs'),a>1,wt)
        for j,(y,w) in enumerate([(a>3,1.),(a>8,1.),(a>24,.8),(n>1,1.),(ns>1,.5),(span>1800,.5)]):
            put((h,'aux'+str(j)),y,wt*threshold_weight*w)
        if not include_sim:continue
        # Average over possible choices of a stopping search in a past window.
        # Of the K searches in that window, K1 leave >=1 visit visible, and
        # K2 leave >1 distinct ad visible. R searches in a follow-up period
        # leave the original task outcome unchanged. Use soft counts for BCE.
        k = meta[f'k{h}'].values
        k1 = meta[f'k1_{h}'].values
        k2 = meta[f'k2_{h}'].values
        for follow in [0,2,4]:
            r = meta[f'post{h}_{follow}'].values if follow else 0
            total = k + r + lag*meta.past_s.values
            num = k1 + r
            pos = k2 + r*(a>1)
            visible = (dates+h+follow<=min(freeze,CHANGE))
            put((h,follow),pos/np.maximum(num,1),extra*wt*visible*num/np.maximum(total,1))
    return np.stack(ys,1).astype('f'),np.stack(ws,1).astype('f'),heads


def cold_examples(log, n, freeze):
    """Generate labeled history for estimating relative user agent effects."""
    u,t,kind = log[:,:3].T
    first_v = np.full(n,1000*DAY,dtype=np.int32)
    first_s = first_v.copy()
    for j,f in enumerate((first_v,first_s)):
        mask=kind==j
        np.minimum.at(f,u[mask],t[mask])
    rows=[]
    for h in (4,2):
        for k in (range(freeze-h+1) if h==4 else [freeze-h]):
            y=future(log,k*DAY,(k+h)*DAY,n)
            ids=np.flatnonzero(y.n.values>0)
            rows.append(pd.DataFrame(dict(id=ids,cut=k,horizon=h,y=y.ads.values[ids]>1,
                warm=first_v[ids]<=k*DAY,
                cold=(first_v[ids]>k*DAY)&(first_s[ids]>k*DAY))))
    return pd.concat(rows,ignore_index=True)


@dataclass
class Panel:
    users: pd.DataFrame
    freeze: int
    horizon: int
    x: pd.DataFrame
    targets: pd.DataFrame
    score: pd.DataFrame
    cold: pd.DataFrame
    tokens: tuple


def assemble(users, log, freeze, horizon, work):
    """Freeze completely before generating any features or labels."""
    assert log[:,1].max()<=freeze*DAY and freeze<=CUTOFF
    n=len(users)
    base=static(users)
    prof=Profiles(users,log,work)
    daily,names=prof.daily(freeze)
    rows=[]
    labels=[]
    for k in range(1,freeze+1):
        x=prof.generate(k)
        g=group_features(x,users)
        ca=calendar(x,daily,names,k,horizon=horizon)
        if k<freeze:
            y=pd.concat([future(log,k*DAY,(k+h)*DAY,n).add_suffix(str(h))
                         for h in HORIZONS if k+h<=freeze],axis=1)
            # Include each warm history only once even if multiple horizons apply.
            mask=(x.v>0)&(y.filter(regex='^n[124]$').max(axis=1)>0)
            ids=np.flatnonzero(mask.to_numpy())
            y=pd.concat([y,search_followup(log,n,k,freeze)],axis=1).iloc[ids].copy()
            y['cut']=k
            y['id']=ids
            labels.append(y)
            rows.append(pd.concat([part.iloc[ids] for part in (x,base,g,ca)],axis=1))
        else:
            score=pd.concat([x,base,g,ca],axis=1)
        print(f'  profile day {k} ready',flush=True)
    del daily
    return Panel(users,freeze,horizon,pd.concat(rows,ignore_index=True),
                 pd.concat(labels,ignore_index=True).fillna(0),score,
                 cold_examples(log,n,freeze),prof.tokens())
