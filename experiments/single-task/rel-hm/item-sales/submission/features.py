"""Per-date snapshots, including training outcomes where available.
Features at t use only data up to and including t. Only `labels` looks
forward, and the loaders select snapshots with fully elapsed outcomes.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from panel import VOLUME, articles

CACHE = Path('snap')

def divide(a, b, fill=-1):
    return np.divide(a, b, out=np.full(b.shape, fill, np.float32), where=b > 0)

class Snapshots:
    def __init__(self, a, panels, price):
        self.a = a
        self.static = articles(a)
        self.ps = panels
        self.price = price
        self.groups = {name:pd.factorize(a[col])[0].astype('int32') for name, col in [('prod', 'product_code'), ('name', 'prod_name'), ('dep', 'department_no'), ('typ', 'product_type_no'), ('sec', 'section_no'), ('color', 'colour_group_code')]}
        self.nd = len(price)
        self.norm = []
        for vol, p in zip(VOLUME, self.ps):
            v = p['n'].sum(axis=-1, keepdims=True)
            norm = (vol / 7) / np.maximum(v, vol / 21)
            self.norm.append(norm)
            p['adj'] = p['n'] * norm
            p['cs'] = p['n'].cumsum(0)
            p['peak'] = np.maximum.accumulate(p['n'], axis=0)
            p['hip'] = np.maximum.accumulate(p['hi'], axis=0)
        self.first = np.minimum(*[p['first'] for p in self.ps])

    def labels(self, t, ids):
        # Save raw outcome and traffic-adjusted outcomes separately per channel.
        sl = slice(t + 1, t + 8)
        h = {}
        for s, (p, norm, vol) in enumerate(zip(self.ps, self.norm, VOLUME)):
            y = p['sale'][sl][:, ids]
            v = p['n'][sl].sum()
            h[f'y{s}'] = y.sum(0)
            h[f'yadj{s}'] = (y * norm[sl]).sum(0)
            h[f'ywk{s}'] = y.sum(0) * vol / max(v, vol / 4.)
            h[f'yvol{s}'] = np.full(len(ids), v)
        return h

    def one(self, t, with_label=True):
        ps = self.ps
        days = np.arange(t, max(-1, t - 42), -1)
        dow = (t + 5) % 7
        ids = np.flatnonzero((ps[0]['rec'][t] < 28) | (ps[1]['rec'][t] < 28))
        h = {'dt':np.full(len(ids), t), 'item':ids, 'dow':np.full(len(ids), dow)}
        def view(m, k=28):
            return m[days[:k, None], ids]
        if with_label and t + 7 < self.nd:
            h.update(self.labels(t, ids))
        h.update({k:v.to_numpy()[ids] for k, v in self.static.items()})
        n0, n1 = (view(p['n']) for p in ps)
        n = n0 + n1
        adj = view(ps[0]['adj']) + view(ps[1]['adj'])
        sale = view(ps[0]['sale']) + view(ps[1]['sale'])
        age = t - self.first[t, ids]
        h['age'] = age
        h['rec'] = np.minimum(*[p['rec'][t, ids] for p in ps])
        h['total'] = ps[0]['cs'][t, ids] + ps[1]['cs'][t, ids]
        h['listprice'] = self.price[t, ids]
        h['n28'] = n.sum(0)
        h['prev7'] = n[7:14].sum(0)
        h['gross7'] = sale[:7].sum(0)
        h['gross3'] = sale[:3].sum(0)
        h['gross28'] = sale.sum(0)
        h['peak14'] = n[:14].max(0)
        for k in (1, 2, 3, 5, 7, 10, 14):
            h[f'n{k}'] = n[:k].sum(0)
            h[f'adj{k}'] = adj[:k].sum(0)
        h['unit'] = (h['gross7'] + 1.5 * (h['gross28'] + h['listprice']) / (h['n28'] + 1)) / (h['n7'] + 1.5)
        h['disc'] = h['unit'] / h['listprice']
        h['adj7v'] = adj[:7].std(axis=0) / (.25 + adj[:7].mean(0))
        h['adjrise'] = (h['adj3'] + 1) / (h['adj7'] + 2.333)
        h['adjrise2'] = (h['adj7'] + 1) / (h['adj14'] + 2)
        h['rise'] = (h['n7'] + 1) / (h['n14'] + 2)
        h['days7'] = (n[:7] > 0).sum(0)
        h['days28'] = (n > 0).sum(0)
        h['q7'] = h['n7'] / (h['n28'] + 1)
        for k in (3, 7, 28):
            h[f'share{k}'] = divide(n1[:k].sum(0), h[f'n{k}'])
        h['shareall'] = ps[1]['cs'][t, ids] / h['total']
        # Use a recent relative product-code rank, not absolute catalog vintage.
        prod = self.a.product_code.to_numpy()
        young = (self.first[t] >= t - 27) & (self.first[t] <= t)
        top = np.percentile(prod[young], 97)
        h['vintage'] = np.arcsinh((prod[ids] - top) / 12000)
        h['vintage_pct'] = np.searchsorted(np.sort(prod[young]), prod[ids]) / young.sum()
        # Lagged demand, launch/stockout and basket state by channel.
        for s, p in enumerate(ps):
            x = (n0, n1)[s]
            z = view(p['adj'])
            paid = view(p['sale'])
            hi = view(p['hi'])
            lagged = p['rec'][t, ids]
            life = p['first'][t, ids]
            age = np.where(life > t, -1, t - life)
            new = {}
            new['age'] = age
            new['rec'] = np.minimum(lagged, 400)
            new['all'] = p['cs'][t, ids]
            new['peak'] = p['peak'][t, ids]
            new['hip'] = p['hip'][t, ids]
            new['price_ratio'] = new['hip'] / h['listprice']
            new['medvol'] = np.full(len(ids), np.median(p['n'][max(0, t - 6):t + 1].sum(axis=1)))
            new['vol0'] = np.full(len(ids), p['n'][t].sum())
            new['vol7'] = np.full(len(ids), p['n'][max(0, t - 6):t + 1].sum())
            for k in (1, 2, 3, 5, 7, 10, 14, 21, 28):
                new[f'q{k}'] = x[:k].sum(0)
                new[f'a{k}'] = z[:k].sum(0)
            for j in range(1, 8):
                new[f'lag{j}'] = x[j]
                new[f'zlag{j}'] = z[j]
            for k in (2, 7, 14, 28):
                new[f'days{k}'] = (x[:k] > 0).sum(0)
                new[f'avg{k}'] = divide(paid[:k].sum(0), new[f'q{k}'])
                new[f'maxp{k}'] = hi[:k].max(0)
                new[f'disp{k}'] = divide(new[f'maxp{k}'], h['listprice'])
                new[f'max{k}'] = x[:k].max(0)
            for k in (7, 21):
                pk = z[:k].argmax(0)
                new[f'when{k}'] = pk
                new[f'min{k}'] = z[:k].min(0)
                new[f'cv{k}'] = z[:k].std(axis=0) / (.2 + z[:k].mean(0))
                new[f'pkrel{k}'] = (z[:3].mean(0) + .2) / (z[:k].max(0) + .2)
            new['qprev'] = x[7:14].sum(0)
            new['qprev2'] = x[14:21].sum(0)
            new['qprev3'] = x[21:28].sum(0)
            new['speed'] = new['all'] / (age + 2)
            new['rel7'] = new['q7'] / (new['all'] + 1.)
            new['rel28'] = new['q28'] / (new['all'] + 1.)
            new['price_change2'] = (new['maxp7'] + 1) / (new['maxp28'] + 1)
            new['preprice'] = divide(paid[7:14].sum(0), new['qprev'])
            for i, j in [(1, 3), (1, 7), (2, 5), (2, 10), (3, 7), (3, 14), (7, 14), (7, 28)]:
                new[f'mom{i}_{j}'] = (new['a' + str(i)] + 1) / (new['a' + str(j)] + j / i)
            new['prevrec'] = np.minimum(p['rec'][t - 1, ids], 400)
            new['gap3'] = np.minimum(p['rec'][t - 3, ids], 400)
            new['gap7'] = np.minimum(p['rec'][t - 7, ids], 400)
            for k in (3, 7, 14):
                new[f'mean_day{k}'] = (z[:k] * np.arange(k)[:, None]).sum(0) / (new[f'a{k}'] + 1e-4)
                new[f'peakday{k}'] = np.where(new[f'q{k}'] > 0, x[:k].argmax(0), -1)
                new[f'pace{k}'] = new[f'a{k}'] / np.clip(age + 1, 1, k)
            new['burst'] = (new['a2'] + .2) / (new['a7'] - new['a2'] + .5)
            new['accel'] = (new['a2'] + .2) * (new['a7'] - new['a5'] + .2) / ((new['a5'] - new['a2'] + .3)**2)
            # Irregular, age-aware moving averages as a scale for prediction.
            if s == 0:
                base = .20 * new['pace3'] + .53 * new['pace7'] + .27 * new['pace14']
            else:
                base = .35 * new['pace3'] + .40 * new['pace7'] + .10 * new['pace14'] + .15 * new['a1']
            h['base' + str(s)] = base * 7
            for key in ['dupe', 'repeat', 'age', 'news', 'freq', 'logsize', 'alone', 'restprice', 'restdisc', 'kids', 'p99', 'full', 'frac', 'cheap', 'othernew']:
                arr = view(p[key])
                for k in (2, 7, 28):
                    new[f'b{key}{k}'] = divide(arr[:k].sum(0), new[f'q{k}'])
                if key in ['dupe', 'logsize', 'alone', 'full', 'frac', 'othernew', 'freq']:
                    new[f'change_{key}'] = new[f'b{key}2'] - new[f'b{key}28']
                    new[f'now_{key}'] = divide(arr[0], x[0])
            h.update({f's{s}_{k}':v for k, v in new.items()})
        h['base'] = h['base0'] + h['base1']
        h['netbase'] = h['unit'] * h['base']
        h['agegap'] = h['s1_age'] - h['s0_age']
        h['breakeven'] = (h['base'] + 1) / (h['adj7'] + 1)
        h['priceof'] = h['s0_maxp7'] - h['s1_maxp7']
        # Within-style variation, channel availability, category momentum
        for name, c in self.groups.items():
            g = c[ids]
            def ag(x):
                return np.bincount(g, x)[g].astype(np.float32)
            r = {}
            if name in ('prod', 'name'):
                r['siblings'] = ag(np.ones_like(g)) - 1
                r['act7'] = ag(h['n7'] > 0) - (h['n7'] > 0)
                r['new7'] = ag(h['age'] < 7) - (h['age'] < 7)
                r['other28'] = ag(h['n28']) - h['n28']
                r['share'] = (h['n7'] + 1) / (ag(h['n7']) + 1)
                r['othergross'] = ag(h['gross7']) - h['gross7']
                r['relative_price'] = h['unit'] * (ag(h['n28']) + 1) / (ag(h['gross28']) + h['unit'])
                for s in (0, 1):
                    for k in ['a7', 'a2', 'q28', 'q1', 'qprev']:
                        col = h[f's{s}_{k}']
                        r[f'{s}oth{k}'] = np.maximum(ag(col) - col, 0.)
                    r[f'{s}tr'] = (r[f'{s}otha2'] + 1) / (r[f'{s}otha7'] + 3.5)
                    r[f'{s}prev'] = (r[f'{s}otha7'] + 1) / (r[f'{s}othqprev'] + 1)
                    r[f'{s}launch'] = ag(h[f's{s}_age'] == 0)
            else:
                for s in (0, 1):
                    a2, a7, a14, a28 = [ag(h[f's{s}_a{k}']) for k in (2, 7, 14, 28)]
                    r[f'{s}tr3'] = (a2 + 10) / (a7 + 35)
                    r[f'{s}tr7'] = (a7 + 10) / (a14 + 20)
                    r[f'{s}tr28'] = (a7 + 10) / (a28 + 40)
                    if name in ('dep', 'sec', 'typ'):
                        r[f'{s}a7'] = a7
                        r[f'{s}act'] = ag(h[f's{s}_q7'] > 0)
                        r[f'{s}launched'] = ag(h[f's{s}_a7'] * (h[f's{s}_age'] < 7)) / (a7 + 1)
                r['renew'] = ag(h['age'] < 7) / (ag(h['n7'] > 0) + 1)
                r['lit'] = ag(h['n7']) / (1 + ag(h['n7'] > 0))
                r['disc'] = ag(h['disc'] * h['n7']) / (1 + ag(h['n7']))
                r['pricerel'] = h['unit'] * (1 + ag(h['n7'])) / (1 + ag(h['gross7']))
            h.update({f'{name}_{k}':v for k, v in r.items()})
        return pd.DataFrame(h, dtype='float32')

def generate(sn, dates, cache=CACHE):
    cache.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    for i, t in enumerate(dates):
        table = sn.one(t)
        table.to_feather(cache / f'{t}.ftr')
        if i % 20 == 0:
            print('Generated', t, table.shape, i + 1, 'snapshots in %.1fs' % (time.monotonic() - t0), flush=True)
