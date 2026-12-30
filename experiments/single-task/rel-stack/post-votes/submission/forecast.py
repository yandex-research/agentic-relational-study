"""Remove a common site-wide effect from training and forecast it forward."""
import numpy as np


def training_factors(d):
    # Estimate common growth/decline in readership from mature threads.
    # The stamp index here consists only of labeled training periods.
    x = d.loc[(d.age>365) & (d.base>.4), ['stamp','base','y']].copy()
    x['y'] = np.minimum(x.y, 3+2*x.base)
    g = x.groupby('stamp')[['y','base']].sum()
    return g.y/g.base


def forecast(series, t):
    # Predict a single multiplier for all threads from past training periods.
    s = series.sort_index()
    lag = t-s.index.values
    assert lag.min() >= 91
    x = np.log(s.values.astype(float))

    # Smooth annual component, estimated from de-trended years.
    phase = lag*2*np.pi/365.25
    P = np.column_stack([np.cos(phase), np.sin(phase), np.cos(2*phase), np.sin(2*phase)])
    year = (lag-46)//365
    w = 1/np.bincount(year)[year]

    def remove_level(v):
        return v-np.bincount(year, weights=w*v)[year]

    p = np.stack([remove_level(k) for k in P.T], axis=1)
    beta = np.linalg.solve((p.T*w)@p + np.diag([1.5,1.5,3.,3.]),
                           p.T@(w*remove_level(x)))
    z = x-P@beta

    # Exponentially smoothed recent level, robust to one-off shifts.
    def level(lo, hi):
        k = (lag>lo)&(lag<=hi)
        mid = np.median(z[k])
        data = z[k].clip(mid-.145, mid+.145)
        return np.average(data, weights=np.exp(-lag[k]/280.))

    recent = level(0,395)
    trend = np.clip(.26*(recent-level(395,850)), -.045, .045)
    return np.exp(recent+trend+beta[0]+beta[2])
