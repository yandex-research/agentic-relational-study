"""Features of a book's audience and reviews."""
import numpy as np
import polars as pl
from data import DB
from text import KEYWORDS


def reduction(aux):
    start = aux['start']
    miss = aux['cnt'] == 0
    def sm(x):
        y = np.add.reduceat(x, start, dtype='f')
        y[miss] = 0
        return y
    return sm


def text_features(aux, t):
    sm = reduction(aux)
    age = t - aux['d']
    v = aux['v']
    r = aux['r']
    F = {}
    for w in [91, 730, 9999]:
        mask = age < w
        cnt = np.maximum(sm(mask), 1)
        for k in ['loglen', 'log_smy', 'stars', 'short', 'long', 'exc', 'htmlr', *KEYWORDS.keys()]:
            x = aux[k]
            F[k + str(w)] = sm(x*mask)/cnt
        for k in ['arc', 'free', 'stars', 'gift', 'classic', 'school', 'seriesw', 'shipping']:
            if w == 730:
                continue
            F['has_'+k + str(w)] = F[k + str(w)]*cnt
        natural = mask & (aux['arc'] == 0) & (aux['free'] == 0)
        F['natural'+str(w)] = sm(natural)
        F['shortv'+str(w)] = sm(mask & (v == 1) & (aux['short'] == 1))
        F['longu'+str(w)] = sm(mask & (v == 0) & (aux['long'] == 1))
    for k in ['loglen', 'log_smy', 'arc', 'stars', 'free']:
        x = aux[k]
        F['first_'+k] = x[aux['start']]
        F['last_'+k] = x[aux['end'] - 1]
        if k.startswith('log'):
            F['max_'+k] = np.maximum.reduceat(x, aux['start'])
            F['min_'+k] = np.minimum.reduceat(x, aux['start'])
    for w in [100, 365]:
        e = np.exp(-np.arange(t + 1)/w).astype('f')[age]
        for k in ['arc', 'free', 'stars', 'short', 'long']:
            F['exp_'+k + str(w)] = sm(e*aux[k])
        F['exp_natural'+str(w)] = sm(e*((aux['arc'] + aux['free']) == 0))
        F['exp_longv'+str(w)] = sm(e*v*(aux['loglen'] > 4))
    return F


def audience_features(aux, t, un, anon):
    sm = reduction(aux)
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    age = t - d
    F = {}
    n = aux['n']
    N = aux['cnt'].astype('f')
    hist = pl.DataFrame({k:aux[k] for k in ('u', 'd', 'r', 'v', 'stars', 'arc', 'loglen')})
    hist = hist.with_columns(pl.Series('pop', np.log1p(N)[p]),
        pl.Series('old', np.log1p(np.maximum(d - d[aux['start']][p], 0))))
    U = hist.group_by('u').agg(pl.len().alias('cnt'),
           pl.col('d').min().alias('first'), pl.col('d').max().alias('last'),
           (pl.col('d') > t - 91).sum().alias('q'), (pl.col('d') > t - 365).sum().alias('yr'),
           *[pl.col(k).sum().alias(k) for k in ('r', 'v', 'stars', 'arc', 'loglen', 'pop', 'old')])
    def user_stat(key):
        z = np.zeros(un, 'f')
        z[U['u'].to_numpy()] = U[key].to_numpy()
        return z
    nc = user_stat('cnt')
    no = np.maximum(1, nc - 1)
    ncu = nc[u]
    recent = age < 91
    yr = age < 730
    nrecent = np.maximum(sm(recent), 1)
    ny = np.maximum(sm(yr), 1)
    def add(key, x, alltime=True, annual=False):
        if alltime:
            F[key + '_all'] = sm(x)/np.maximum(N, 1)
        F[key + '_q'] = sm(x*recent)/nrecent
        if annual:
            F[key + '_y'] = sm(x*yr)/ny
    def add_loo(key, prior):
        other = (user_stat(key)[u] - hist[key].to_numpy())/no[u]
        x = np.where(ncu < 2, prior, other)
        add('usr_'+key, x, annual=key in ('pop', 'r'))
        if key == 'r':
            add('residual', r - x, annual=True)
    lnc = np.log(ncu + 1)
    add('usr_log', lnc, annual=True)
    add('usr_once', ncu == 1)
    add('usr_high', ncu >= 40)
    add('usr_low', ncu <= 5)
    add('usr_weight', 1/(ncu + .1), annual=True)
    add('usr_anon', anon[u])
    add('usr_id', u.astype('f'), annual=True)
    add('usr_early', u < 300000)
    add('usr_late', u >= 1500000)
    add('usr_yr', np.log1p(user_stat('yr'))[u])
    add('usr_qcount', np.log1p(user_stat('q'))[u])
    add('usr_qfrac', (user_stat('q')/np.maximum(nc, 1))[u], alltime=False)
    add('usr_today', user_stat('first')[u] == d)
    add('usr_last', user_stat('last')[u] == d)
    add('usr_age', np.log1p(d - user_stat('first')[u]))
    add('usr_active', user_stat('last')[u] > t - 183)
    add('usr_span', np.log1p(user_stat('last') - user_stat('first'))[u])
    for key, prior in [('r', 4.4), ('v', .77), ('stars', .28), ('arc', .03), ('loglen', 5.), ('pop', 4), ('old', 5)]:
        add_loo(key, prior)
    # Reviewing in batches vs single purchases
    cnt_day = hist.select(pl.len().over('u', 'd').alias('batch'))['batch'].to_numpy().astype('f')
    add('usr_batch', np.log(cnt_day), annual=True)
    add('usr_bulk', cnt_day > 1)
    add('usr_batch_frac', cnt_day/ncu)
    add('usr_one_day', cnt_day == ncu)
    # Coverage of distinct audience segments
    for k, x in [('count', ncu), ('batch', cnt_day), ('id', u)]:
        F[f'usr_max{k}'] = np.maximum.reduceat(x, aux['start'])
        F[f'usr_min{k}'] = np.minimum.reduceat(x, aux['start'])
        F[f'usr_latest{k}'] = x[aux['end'] - 1]
        F[f'usr_first{k}'] = x[aux['start']]
    return F


def customers():
    c = pl.read_parquet(DB/'customer.parquet').sort('customer_id')
    return len(c), c.select(pl.col('customer_name').fill_null('Amazon Customer').str.to_lowercase().str.contains('amazon customer|kindle customer')).to_series().to_numpy()
