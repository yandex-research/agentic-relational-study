"""A monthly panel of the book, launch and neighboring author activity."""
import numpy as np


def panel_sequence(aux, t, ids, groups, un, length=25):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    n = aux['n']
    N = aux['cnt']
    start = aux['start']
    age = t - d
    A = age[start]
    width = 91/3
    periods = np.arange(length)
    def lookup(binidx, weights, count):
        return np.bincount(binidx, weights=weights, minlength=count*length).reshape(count, length).astype('f')
    prd = np.minimum(age*3 // 91, length - 1)
    au = groups['author'].to_numpy()
    anchors = au[p]
    author_bin = anchors*length + prd
    ck = groups['cat'].to_numpy()
    cat = ck[p]
    ct = ck.max() + 1
    cat_bin = cat*length + prd
    # exposure of relatively mature titles, in units of average recent monthly activity
    old = age + 120 <= A[p]
    exposure = lookup(cat_bin, old, ct)
    global_rate = exposure.sum(0)
    relative = global_rate/(global_rate[:6].mean() + 1)
    norm = (exposure + .001*global_rate[None, :])/(exposure[:, :6].mean(1, keepdims=True) + .001*global_rate[:6].mean())
    author_hist = lookup(author_bin, None, au.max() + 1)
    author_launch = lookup(author_bin, age >= A[p] - 20, au.max() + 1)
    author_v = lookup(author_bin, v, au.max() + 1)
    # Row-local target-book aggregates. The per-row gather is done after all context operations.
    loc = np.full(n, -1, 'i')
    loc[ids] = np.arange(len(ids))
    valid = loc[p] >= 0
    b = loc[p[valid]]*length + prd[valid]
    def agg(x):
        return lookup(b, x[valid] if x is not None else None, len(ids))
    own = agg(None)
    C = np.maximum(1, own)
    ov = agg(v)
    launch = agg(age >= A[p] - 20)
    R = []
    def add(x):
        R.append(np.broadcast_to(x, own.shape).astype('f'))
    add(np.ones_like(C))
    add(np.log1p(own))
    add(np.log1p(ov))
    add(np.log1p(own - ov))
    add(agg(r - 4.4)/C)
    add(agg(aux['loglen'] - 5)/C*.5)
    add(agg(aux['stars'])/C)
    add(agg(aux['arc'])/C)
    nc = np.bincount(u, minlength=un).astype('f')
    add(agg(np.log1p(nc)[u] - 2.65)/C*.6)
    add(agg(aux['gift'])/C)
    add(np.log1p(launch))
    add(ov/C)
    add(own/N[ids, None].clip(1))
    add((A[ids, None] // width) >= periods)
    add(np.log1p(np.maximum(A[ids, None] - periods*width, 0))*.3 - 1.)
    add((np.log1p(periods*width) - 4)*.5)
    add(np.cos(2*np.pi*((periods + .5)*width + 45)/365))
    add(np.sin(2*np.pi*((periods + .5)*width + 45)/365))
    add(np.log(1 + relative) - .7)
    add(np.log(1 + norm[ck[ids]]) - .7)
    a = au[ids]
    peer = author_hist[a] - own
    authsize = np.bincount(au)[a]
    add(np.log1p(peer)*.5)
    add(np.log1p(author_launch[a] - launch)*.5)
    add(np.log1p(author_v[a] - ov)*.5)
    add(np.log1p(peer/np.maximum(1, authsize[:, None] - 1)))
    return np.stack(R, axis=-1).astype(np.float16)
