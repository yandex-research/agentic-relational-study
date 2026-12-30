import numpy as np
import polars as pl
from data import WORK


def hist_features(aux, t):
    # All arguments here (and for other snapshot computations) use log rows through t only.
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    n = aux['n']
    F = {}
    from context import reduction
    sm = reduction(aux)
    def ratio(a, b):
        return a/np.maximum(b, 1e-6)
    N = aux['cnt']
    idx = aux["end"] - 1
    ix0 = aux["start"]
    idx = np.where(N == 0, ix0, idx)
    age = t - d
    A = age[ix0]
    R = age[idx]
    F.update(count=N, age=A, rec=R, span=A - R)
    for i in [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50]:
        F[f'lag{i}'] = np.where(N > i, age[idx - i], t + 1)
        F[f'gap{i}'] = np.where(N > i, age[idx - i] - R, t + 1)
    F['firstgap'] = np.where(N > 1, A - age[np.minimum(ix0 + 1, len(d) - 1)], -1)
    F['gapall'] = (A - R)/(np.maximum(N - 1, 1))
    gap = np.diff(d, prepend=d[0]).astype('f')
    gap[ix0] = 0
    F['gapstd'] = np.sqrt(np.maximum(ratio(sm(gap*gap), np.maximum(N - 1, 1)) - F['gapall']**2, 0))
    F['maxgap'] = np.maximum.reduceat(gap, ix0)
    F['last_rate'] = (R + 10)/(10 + F['gapall'])
    # active periods and review intensity, including history prior to recent quarter
    for w in [1, 3, 7, 14, 21, 30, 45, 60, 75, 91, 120, 150, 182, 225, 273, 330, 365, 455, 545, 730,
        910, 1095, 1460, 1825, 2190]:
        F['n'+str(w)] = sm(age < w)
    F['n0'] = np.zeros(n, 'f')
    for k in range(1, 11):
        F[f'q{k}'] = sm((age >= k*91) & (age < (k + 1)*91))
    F['prior'] = N - F['n91']
    F['prioryr'] = F['n455'] - F['n91']
    for w in [7, 30, 91, 182, 365]:
        prev = np.diff(age // w, prepend=-1) != 0
        prev[ix0] = True
        F[f'nperiod{w}'] = sm(prev)
        if w < 365:
            F[f'nperiod{w}_365'] = sm(prev & (age < 365))
            F[f'nperiod{w}_730'] = sm(prev & (age < 730))
    for w in [30, 91, 182, 365, 730, 9999]:
        s = age < w
        cnt = F.get('n'+str(w), N)
        name = str(w)
        F['r'+name] = ratio(sm(r*s), cnt)
        F['rv'+name] = ratio(sm(v*r*s), sm(v*s))
        F['v'+name] = ratio(sm(v*s), cnt)
        F['nv'+name] = sm(v*s)
        F['nu'+name] = cnt - F['nv'+name]
        F['bad'+name] = ratio(sm((r <= 3) & s), cnt)
        F['nr5'+name] = sm((r == 5) & s)
        F['rstd'+name] = np.sqrt(np.maximum(0, ratio(sm(r*r*s), cnt) - F['r'+name]**2))
        F['meanrec'+name] = ratio(sm(age*s), cnt)
        F['avggap'+name] = (np.minimum(w, A) - R + 1)/np.maximum(cnt, 1)
        F['rate'+name] = cnt/(np.minimum(w, A) + 20)
    for k, x in {'v':v, 'r':r, 'user_id':u}.items():
        F['last_'+k] = x[idx]
        F['first_'+k] = x[ix0]
    F['rec_v'] = np.minimum.reduceat(np.where(v > 0, age, 4000), ix0)
    F['age_v'] = np.maximum.reduceat(np.where(v > 0, age, -1), ix0)
    F['rec_u'] = np.minimum.reduceat(np.where(v == 0, age, 4000), ix0)
    F['age_u'] = np.maximum.reduceat(np.where(v == 0, age, -1), ix0)
    F['rec5'] = np.minimum.reduceat(np.where(r == 5, age, 4000), ix0)
    for w in [7, 30, 60, 120, 200, 365, 730]:
        e = np.exp(-np.arange(t + 1)/w).astype('f')[age]
        F['exp'+str(w)] = sm(e)
        F['rate_exp'+str(w)] = sm(e)/(1.1 - np.exp(-A/w))
        F['vexp'+str(w)] = sm(e*v)
        F['uexp'+str(w)] = sm(e*(1 - v))
    for a, b in [(30, 91), (91, 182), (91, 365), (182, 365), (91, 730), (365, 730), (365, 1095),
        (91, 9999), (365, 9999)]:
        F[f'trend{a}_{b}'] = (F['n'+str(a)] + 1)/(F.get('n'+str(b), N) + 2)
    F['count_log_age'] = sm(np.log(age + 2))/np.maximum(N, 1)
    # simple seasonality
    season = (364 - (age - 1)%365)%365
    for w in (60, 91, 140):
        match = season < w
        F[f'season{w}'] = sm(match)
        F[f'season_frac{w}'] = sm(match)/(N + 1)
        F[f'season_rate{w}'] = (sm(match & (age <= 1095)) + 1)/(F['n1095'] + 4)
    for k in [1, 2, 3]:
        F[f'prevyr{k}'] = sm((age > 365*k - 91) & (age <= 365*k))
    return F


def snapshot(reviews, t, n):
    r = reviews.filter(pl.col('d') <= t)
    aux = dict(n=n)
    aux.update({k:r[k].to_numpy() for k in r.columns})
    cnt = np.bincount(aux['p'], minlength=n).astype(np.int32)
    ends = cnt.cumsum()
    starts = np.minimum(ends - cnt, len(aux['p']) - 1)
    aux.update(cnt=cnt, end=ends, start=starts)
    return aux


def save_subset(F, ids, prefix, t):
    frame = pl.DataFrame({k:np.asarray(x[ids], dtype='f') for k, x in F.items()})
    frame.write_parquet(WORK/f'{prefix}{t}.parquet', compression='lz4')


def get_labels(t, source, rev=None):
    labels = source.filter(pl.col('t') == t).sort('p')
    if len(labels) == 0:
        assert rev is not None
        hist = rev.filter((pl.col('d') > t - 91) & (pl.col('d') <= t))['p'].unique().sort()
        nxt = rev.filter((pl.col('d') > t) & (pl.col('d') <= t + 91))['p'].unique()
        labels = pl.DataFrame(dict(p=hist, t=np.full(len(hist), t, np.int32),
            y=(~hist.is_in(nxt.implode())).cast(pl.Float32)))
    return labels


def save_data(labels):
    t = labels['t'][0]
    labels.write_parquet(WORK/f'y{t}.parquet')
    return labels['p'].to_numpy()

