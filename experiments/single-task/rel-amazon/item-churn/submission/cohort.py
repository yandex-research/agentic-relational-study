"""Local features on numeric customer / product keys in the given database."""
import numpy as np
from context import reduction


def cohort_features(aux, t, un):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    ix = aux['start']
    N = aux['cnt']
    n = len(N)
    F = {}
    # The upper tail of the numeric customer distribution differs greatly by product area.
    # Estimate the local envelope nonparametrically.
    umax = np.where(N > 0, np.maximum.reduceat(u, ix), 0)
    from scipy.ndimage import percentile_filter
    for w in [31, 201]:
        q = percentile_filter(umax, percentile=90, size=w, mode='nearest')
        F[f'cohort_p90_{w}'] = q
        F[f'cohort_res{w}'] = delta = umax - q
        F[f'cohort_abs{w}'] = np.abs(delta)
        F[f'cohort_share{w}'] = sm(np.abs(u - q[p]) < 100*w)/np.maximum(1, N)
    # concentration and reach of key cohorts
    y = umax[p] - u
    F['cohort_d2'] = np.minimum.reduceat(np.where(y > 0, y, 2000000), ix)
    F['cohort_d3'] = np.minimum.reduceat(np.where(y > F['cohort_d2'][p], y, 2000000), ix)
    nuser = np.bincount(u, minlength=un)
    F['cohort_freq'] = nuser[umax]
    for w in [8, 100, 1000, 20000]:
        tail = y < w
        cnt = sm(tail)
        mn = np.minimum.reduceat(np.where(tail, u, 2000000), ix)
        F[f'tail_n{w}'] = cnt
        F[f'tail_frac{w}'] = cnt/np.maximum(1, N)
        F[f'tail_dense{w}'] = cnt/(umax - mn + 1.)
        if w in [8, 1000]:
            F[f'tail_last{w}'] = np.minimum.reduceat(np.where(tail, age, t + 1), ix)
            F[f'tail_prop{w}'] = sm((age < 365) & tail)/np.maximum(1, cnt)
            F[f'tail_mean{w}'] = sm(v*tail)/np.maximum(1, cnt)
            F[f'tail_ncust{w}'] = sm(np.log(nuser[u] + 1)*tail)/np.maximum(1, cnt)
            F[f'tail_minfreq{w}'] = nuser[np.minimum(mn, un - 1)]
    return F
