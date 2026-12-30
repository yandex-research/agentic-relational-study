"""Per-event neural inputs and multi-task training labels."""
import numpy as np
import polars as pl


def sequence(aux, t, ids, un, length=24):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    n = aux['n']
    N = aux['cnt']
    start = aux['start']
    pos = aux['end'][ids, None] - 1 - np.arange(length, dtype='i')
    valid = pos >= start[ids, None]
    pos = pos.clip(0, None)
    ind = pos[valid]
    dates = d[ind]
    ages = t - dates
    usr = u[ind]
    pid = p[ind]
    A = t - d[start[pid]]
    values = []
    def add(x):
        values.append(np.asarray(x, dtype='f'))
    add(np.ones_like(ages))
    # Recency and event spacing
    add((np.log1p(ages) - 5)*.6)
    add(np.exp(-ages/90))
    add(np.exp(-ages/365))
    add(ages < 91)
    add((np.log1p(A - ages) - 4)*.5)
    add(ages/(A + 3))
    add(ind == start[pid])
    add(ind == aux['end'][pid] - 1)
    gap = np.where(ind > start[pid], dates - d[ind - 1], 0)
    add(np.log1p(gap)*.5 - 1.6)
    add(gap == 0)
    add(np.cos(2*np.pi*(ages + 45)/365))
    add(np.sin(2*np.pi*(ages + 45)/365))
    add(np.log1p(ind - start[pid])*.5 - 1.2)
    add((r[ind] - 4.4))
    add(v[ind] - .7)
    add((aux['loglen'][ind] - 5)*.65)
    add((aux['log_smy'][ind] - 3)*.65)
    for key in ['stars', 'arc', 'free', 'ebook', 'school', 'gift', 'seriesw', 'shipping', 'classic', 'excited']:
        add(aux[key][ind])
    # Context of the reader at the snapshot (not at the event).
    add(usr/500000. - 1.8)
    nc = np.bincount(u, minlength=un).astype('f')
    add(np.log1p(nc[usr])*.7 - 1.9)
    uc = np.full(un, t + 1, 'i')
    np.minimum.at(uc, u, d)
    add(np.log1p(dates - uc[usr])*.4 - 1.4)
    ul = np.zeros(un, 'i')
    np.maximum.at(ul, u, d)
    add(np.log1p(ul[usr] - dates)*.4 - 1.4)
    def umean(x, ref, scale):
        sums = np.bincount(u, weights=x, minlength=un).astype('f')
        other = (sums[usr] - x[ind] - ref*(nc[usr] - 1))/nc[usr]
        add(other*scale)
    umean(r, 4.4, 1.4)
    umean(v, .75, 2.4)
    umean(np.log1p(N).astype('f')[p], 4., .65)
    umean(np.log1p(d - d[start][p]).astype('f'), 5., .65)
    umean(aux['loglen'], 5., .7)
    z = np.zeros((len(valid), length, len(values)), np.float16)
    z[valid] = np.column_stack(values)
    return z


def aux_labels(t, rev, ids, n):
    sub = rev.filter((pl.col('d') > t) & (pl.col('d') <= t + 91))
    def count(f):
        return np.bincount(f['p'].to_numpy(), minlength=n)[ids]
    c = count(sub)
    short = count(sub.filter(pl.col('d') <= t + 31))
    later = count(sub.filter(pl.col('d') > t + 60))
    return np.column_stack([c == 0, c < 2, c < 4, c < 8, short == 0, later == 0]).astype('f')
