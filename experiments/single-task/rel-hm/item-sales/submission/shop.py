"""Order composition and lifecycle state indicators.

The online channel can change very quickly. Among other things, we
look at the mix of one-off orders and multi-size orders relative to
the customers' usual behaviour, and shopping with other new items.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from panel import data, catalog, D, N, START

EXTRA = Path('additional')

def group_sum(keys, values=None):
    return np.bincount(keys, values).astype('float32')[keys]


def prior(x, g):
    # g indexes customer, in chronological order
    return pd.Series(x).groupby(g, sort=False).cumsum().to_numpy() - x


def divide(x, n):
    return x / np.maximum(n, 1)


def transactions(cutoff=D - 1):
    t = data('transactions')
    d = (t.t_dat - START).dt.days.to_numpy('int32')
    k = d.searchsorted(cutoff + 1)
    t = t.iloc[:k]
    return d[:k], t.customer_id.to_numpy('int32'), t.article_id.to_numpy('int32'), (t.sales_channel_id.to_numpy('int32') - 1), np.round(t.price.to_numpy() * 590, 2).astype('float32')


def shopper(a, s, d, c, i, pr, cutoff):
    nd = cutoff + 1
    start = time.monotonic()
    basket = pd.factorize(d.astype(np.int64) * 2000000 + c)[0].astype('int32')
    unique = ~pd.Series(basket).duplicated().to_numpy()
    ds = d[unique]
    cs = c[unique]
    bsz = np.bincount(basket).astype('float32')
    prior_visits = prior(np.ones(len(cs), np.int32), cs)
    days_ago = pd.Series(ds).groupby(cs, sort=False).diff().fillna(125).to_numpy(np.float32)
    prevsize = prior(bsz, cs)
    pastsize = np.log((prevsize + 8) / (prior_visits + 2))
    # Duplicate quantities are frequently orders in more than one size
    dupe = pd.Series(basket.astype(np.int64) * N + i).duplicated().to_numpy()
    dupe_by = np.bincount(basket, dupe).astype('float32')
    usualdupe = (prior(dupe_by, cs) + 1) / (prevsize + 8)
    prevsolo = (prior((bsz == 1).astype('float32'), cs) + .85) / (prior_visits + 3)
    diff = pd.Series(d).groupby(c.astype(np.int64) * N + i, sort=False).diff().fillna(999).to_numpy(dtype='float32')
    prod = pd.factorize(a.product_code)[0].astype('int32')
    same = pd.Series(basket.astype(np.int64) * N + prod[i]).duplicated().to_numpy()
    idx = d * N + i
    def aggregate(x=None): return np.bincount(idx, x, minlength=N * nd).astype(np.float32).reshape(nd, N)
    def sku_day(x): return x[d, i]
    def panel_max(x):
        y = np.zeros(nd * N, np.float32)
        np.maximum.at(y, idx, x)
        return y.reshape(nd, N)
    def center(x): return x - (np.bincount(d, x) / np.maximum(1, np.bincount(d))).astype(np.float32)[d]
    def others(x, empty=0):
        return np.where(bsz[basket] > 1, (group_sum(basket, x) - x) / np.maximum(1, bsz[basket] - 1), empty)
    n = aggregate()
    peakp = panel_max(pr)
    ratio = pr / sku_day(np.maximum.accumulate(peakp, axis=0))
    age = np.arange(nd, dtype=np.int16)[:, None] - np.minimum.accumulate(np.where(n > 0, np.arange(nd, dtype=np.int16)[:, None], 999), axis=0)
    new = (sku_day(age) < 3).astype('float32')
    release = (sku_day(age) == 0).astype('float32')
    early = (sku_day(age) < 10).astype('float32')
    first = np.bincount(basket, early).astype('float32')
    high = prior(first, cs) / (prevsize + 3)
    recent = np.log1p(np.minimum(120, days_ago)).astype('float32')
    single = (bsz[basket] == 1).astype('float32')
    print('Basket preparation', s, round(time.monotonic() - start, 1), flush=True)
    out = {'n':n, 'age':age}
    # User mix and shortage proxies
    out['solo'] = aggregate(center(single))
    out['rel_solo'] = aggregate(center(single - prevsolo[basket]))
    out['prev'] = aggregate(center(pastsize[basket]))
    out['activity'] = aggregate(center(recent[basket]))
    out['rep3'] = aggregate(days_ago[basket] <= 3)
    out['fresh'] = aggregate(center((prior_visits[basket] == 0).astype('float32')))
    out['prevnew'] = aggregate(center(high[basket]))
    out['sized'] = aggregate(center(dupe.astype('float32') - usualdupe[basket]))
    out['usually'] = aggregate(center(usualdupe[basket]))
    out['dupe'] = aggregate(dupe)
    out['exchg'] = aggregate((diff > 0) & (diff <= 26))
    out['multi'] = aggregate(same & ~dupe)
    out['otherdup'] = aggregate(others(dupe.astype('float32'), .12))
    out['relative'] = aggregate(center(np.log(bsz[basket]) - pastsize[basket]))
    out['today'] = aggregate(others(release))
    out['new'] = aggregate(center(others(new)))
    out['launch'] = aggregate(center(others(early)))
    out['discount'] = aggregate(center(others((ratio < .8).astype('float32'), 0.)))
    out['popular'] = aggregate(center(others(np.log(sku_day(n)), 2.)))
    out['ppp'] = aggregate(center(others(np.log(pr), 2.8)))
    out['promo'] = aggregate(center((ratio < .80).astype('float32')))
    out['full'] = aggregate(ratio > .97)
    out['fullval'] = aggregate(pr * (ratio > .97))
    out['sale'] = aggregate(pr)
    out['avg'] = divide(out['sale'], n)
    out['peakp'] = peakp
    out['busy'] = aggregate(center(np.log1p(prior_visits[basket])))
    out['unusual'] = aggregate(center(single * pastsize[basket]))
    # Different departments have very different propensities for repeat and multi-size shopping
    dep = pd.factorize(a.department_no)[0].astype('int32')
    group = d * 400 + dep[i]
    expo = group_sum(group)
    out['depsolo'] = aggregate(single - (group_sum(group, single) + 6) / (expo + 40))
    out['depdup'] = aggregate(dupe - (group_sum(group, dupe) + 4) / (expo + 40))
    cust = data('customer').sort_values('customer_id')
    cage = cust.age.fillna(35).clip(16, 78).to_numpy('float32')[c]
    out['relage'] = aggregate(cage - (group_sum(group, cage) + 1400) / (expo + 40))
    print('Processed shoppers', s, len(out), round(time.monotonic() - start, 1), flush=True)
    return out


def more_features(p, t, ids, s):
    d = np.arange(t, max(t - 28, -1), -1)
    idx = d[:, None]
    def part(key): return p[key][idx, ids]
    n = part('n')
    h = {}
    q = {k:n[:k].sum(0) for k in (1, 2, 3, 7, 14, 28)}
    for key in ['relative', 'depsolo', 'depdup', 'relage', 'exchg', 'multi', 'popular', 'launch', 'activity', 'busy', 'prev', 'usually', 'otherdup', 'sized', 'rep3', 'rel_solo', 'solo', 'fresh', 'discount', 'ppp', 'new', 'today', 'unusual', 'prevnew', 'promo']:
        a = part(key)
        z = {k:a[:k].sum(0) for k in (1, 2, 3, 7, 28)}
        for k in ([3, 7, 28] if s or key in ('multi', 'launch', 'promo') else [7]):
            h[f'{key}{k}'] = z[k] / (q[k] + 1)
        if s:
            h[f'{key}C'] = (z[3] / (q[3] + 1) - (z[28] - z[3]) / (q[28] - q[3] + 1))
            if key in ['relative', 'depsolo', 'depdup', 'sized', 'solo', 'busy', 'rep3', 'activity', 'today', 'new', 'launch', 'prevnew', 'popular']:
                h[f'{key}1'] = z[1] / (q[1] + 1)
                h[f'{key}2'] = z[2] / (q[2] + 1)
    # High-volume orders, promotion and launch paths
    for key in ['dupe', 'full', 'fullval', 'solo', 'sale']:
        vals = part(key)
        if key == 'solo': vals = n * (.84) - vals
        for k in [3, 7, 14]:
            h[f'c{key}{k}'] = vals[:k].sum(0)
        if s:
            h['c' + key + '1'] = vals[0]
            h[key + '_recent'] = (vals[:2].sum(0) + .5) / (vals[:7].sum(0) + 1.75)
    if s:
        # Multi-quantity baskets disappear when the size run breaks
        dcount = part('dupe')
        for k in (7, 14, 28):
            h[f'daydupe{k}'] = (dcount[:k] > 0).sum(0)
            h[f'depleted{k}'] = (n[:k] * (np.cumsum(dcount[:k], axis=0) == 0)).sum(0)
        h['dubrec'] = np.where(dcount.sum(0) > 0, (dcount > 0).argmax(0), 30)
        h['multirec'] = np.where(part('multi').sum(0) > 0, (part('multi') > 0).argmax(0), 30)
        h['multiq'] = (part('multi')[:7].sum(0) + 1) / (q[7] + 10)
        h['duprecent'] = (dcount[:3].sum(0) + .5) / (q[3] + 4) - (dcount[3:].sum(0) + 1) / (q[28] - q[3] + 9)
        # Sustained availability vs irregular/short refill bursts
        for k in [7, 14, 28]:
            x = n[:k]
            for v in (2, 5, 12):
                h[f'count{k}_{v}'] = (x >= v).sum(0)
            if len(x) >= 7:
                end = x[:len(x) // 2 * 2]
                pairs = end[::2] + end[1::2]
                h[f'pairmax{k}'] = pairs.max(0)
                h[f'peakrat{k}'] = (pairs[0] + 1) / (pairs.max(0) + 1)
        x = n[:7]
        h['vtr'] = ((x[0] + 1) * (x[2] + 1)) / (x[1] + 1)**2
        h['vola'] = np.abs(np.diff(np.sqrt(x + .2), axis=0)).mean(0)
        h['surge'] = (q[3] + 2) / (np.max(n[3:17], axis=0) * 3 + 2)
        h['peak14prev'] = n[3:17].max(0)
        h['surge1'] = (q[1] + 1) / (np.max(n[1:12], axis=0) + 1)
        h['surge2'] = (q[2] + 1) / (np.max(n[2:12], axis=0) * 2 + 1)
    return {'ext%d_' % s + k:v for k, v in h.items()}


def build(dates, cutoff, cache=EXTRA):
    from learn import load
    cache.mkdir(parents=True, exist_ok=True)
    a = catalog()
    d, c, i, s, pr = transactions(cutoff)
    ids = {t:load(t, columns=['item']).item.to_numpy('int32') for t in dates}
    for k in (1, 0):
        mask = (s == k)
        p = shopper(a, k, d[mask], c[mask], i[mask], pr[mask], cutoff)
        for j, t in enumerate(dates):
            now = more_features(p, t, ids[t], k)
            out = pd.DataFrame(now, dtype='float32')
            out.to_feather(cache / f'{t}_{k}.ftr')
            if j % 60 == 0: print('Buyer features', k, j, out.shape, flush=True)
        del p
