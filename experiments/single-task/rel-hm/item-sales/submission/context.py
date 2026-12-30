"""Item lifecycle and sales relative to category traffic."""
from pathlib import Path
import time
import pandas as pd
import numpy as np
from panel import VOLUME
from learn import CACHE, load, sample
from shop import EXTRA

CONTEXT = Path('ctx')


def season_group(a):
    p = a.product_type_name
    d = a.detail_desc.fillna('').str.lower()
    return np.select([
        p.isin(['Jacket', 'Coat', 'Boots', 'Scarf', 'Beanie', 'Gloves', 'Outdoor Waistcoat', 'Bootie']),
        p.isin(['Sweater', 'Cardigan', 'Hoodie', 'Sweatshirt', 'Jumpsuit/Playsuit']) | d.str.contains('fleece|wool|chunky knit'),
        p.isin(['Trousers', 'Leggings/Tights', 'Blazer', 'Suit', 'Outdoor Trousers']),
        p.isin(['Shorts', 'Sandals', 'Bikini top', 'Swimwear bottom', 'Swimsuit', 'Swimwear top', 'Flip flop', 'Swimwear set', 'Vest top']),
        p.isin(['Dress', 'Skirt', 'Blouse', 'Top', 'Shirt', 'T-shirt']) & d.str.contains('sleeveless|short sleeves|linen|straps'),
        p.isin(['Dress', 'Skirt', 'Blouse', 'Top', 'Shirt', 'T-shirt']),
        a.product_group_name.isin(['Underwear', 'Socks & Tights', 'Nightwear'])],
        [0, 1, 2, 3, 4, 5, 6], 7).astype(np.int32)


class Context:
    def __init__(self, a, panels):
        self.a = a
        self.ps = panels
        self.weather = season_group(a)
        self.groups = {'type':pd.factorize(a.product_type_no)[0], 'section':pd.factorize(a.section_no)[0],
                     'season':self.weather, 'cut':a.groupby(['index_code', 'product_type_no']).ngroup().to_numpy(),
                     'dep':pd.factorize(a.department_no)[0]}
        self.agg = []
        for p, vol in zip(panels, VOLUME):
            v = p['n'].sum(axis=1)
            z = p['n'] * ((vol / 7) / np.maximum(v, vol / 21))[:, None]
            p['sadj'] = z
            d = np.arange(len(v))[:, None]
            p['prevpeak'] = np.maximum.accumulate(np.where(p['n'] >= 6, d, -999), axis=0).astype(np.int16)
            p['firstreal'] = np.minimum.accumulate(np.where(p['n'].cumsum(0) >= 8, d, 999), axis=0).astype(np.int16)
            self.agg.append({k:np.stack([np.bincount(g, row) for row in z]).astype('float32') for k, g in self.groups.items()})

    def one(self, t, ids):
        h = {'ctxseason':self.weather[ids]}
        days = np.arange(t, max(-1, t - 28), -1)
        for s, (p, ag) in enumerate(zip(self.ps, self.agg)):
            x = p['n'][days[:, None], ids]
            z = p['sadj'][days[:, None], ids]
            n7 = x[:7].sum(0);n28 = x.sum(0)
            age = t - p['first'][t, ids]
            alive = age >= 0
            # More robust effective launch dates than a single first sale
            r = {}
            r['age8'] = np.maximum(-1, t - p['firstreal'][t, ids])
            r['prevhit'] = np.minimum(400, t - p['prevpeak'][t - 1, ids])
            r['gap3'] = np.minimum(400, t - p['prevpeak'][t - 3, ids])
            r['gap7'] = np.minimum(400, t - p['prevpeak'][t - 7, ids])
            cz = np.cumsum(z, axis=0)
            st = np.cumsum(x, axis=0)
            for k in (3, 7):
                # Time to sell k recent units and pace of turnover
                r[f'lagto{k}'] = np.where(n28 >= k, np.argmax(st >= k, axis=0), 31)
            for days_n in ([7, 14, 28] if s else [14]):
                m = min(days_n, len(x))
                zz = z[:m]
                vol = cz[m - 1]
                sm = cz[:m]
                for level in ([.5, .9] if days_n < 28 else [.95]):
                    dur = 1 + np.argmax(sm >= vol * level, axis=0)
                    r[f'duration{days_n}i{int(level * 100)}'] = np.where(vol > 0, dur, 0)
                    r[f'activity{days_n}i{int(level * 100)}'] = vol * level / (dur + 1)
                prior = (vol + 2) / np.clip(age + 1, 2, m)
                # number of days since a low / high relative to pace
                r[f'lastpeak{days_n}'] = np.where(zz.max(0) > 0, np.argmax(zz >= zz.max(0) * .62, axis=0), 32)
                r[f'stock{days_n}'] = np.argmin(np.concatenate([zz > prior * .35, np.zeros_like(zz[:1], bool)]), axis=0)
                r[f'mad{days_n}'] = np.median(np.abs(np.diff(zz, axis=0)), axis=0) / (.5 + prior)
                r[f'cv{days_n}'] = np.sqrt(((zz - prior)**2).sum(0) / m) / (.75 + prior)
                r[f'peak2{days_n}'] = np.partition(zz, -2, axis=0)[-2]
                r[f'peaks{days_n}'] = (zz > prior * .5).sum(0)
            # demand changes vs. peers after removing day of week / market
            for key, mat in ag.items():
                if not s and key not in ('season', 'type', 'section'): continue
                g = self.groups[key][ids]
                v = mat[days]
                w = v[:7].mean(0)
                spread = 24. if key in ['dep', 'cut'] else 40.
                adj = z[:7] * np.clip(((w + spread) / (v[:7] + spread))[:, g], .48, 2.1)
                prefix = key + '_'
                for k in (1, 3):
                    if not s and k == 1: continue
                    r[prefix + f'rate{k}'] = adj[:k].mean(0)
                r[prefix + 'rel1'] = (adj[0] + 1) / (adj.mean(0) + 1)
                r[prefix + 'rel3'] = (adj[:3].mean(0) + .5) / (adj.mean(0) + .5)
                if key == 'season' or key == 'type':
                    r[prefix + 'd1'] = (v[0, g] + spread) / (w[g] + spread)
                    r[prefix + 'week'] = (w[g] + spread) / (v[7:14].mean(0)[g] + spread)
                # Size of item within the sector, cross-sectional depth
                def agg(a): return np.bincount(g, a)[g].astype(np.float32)
                avg = agg(n7) / (agg(n7 > 0) + 1)
                r[prefix + 'pop'] = (n7 + 1) / (avg + 1)
                r[prefix + 'pop3'] = (cz[2] + .5) / (agg(cz[2]) / (1 + agg(cz[2] > 0)) + .5)
                r[prefix + 'launches'] = agg((age < 7) & alive) / (agg(n7 > 0) + 2)
                if s and key not in ('cut', 'dep'):
                    r[prefix + 'depth'] = agg(n7 > 20) / (agg(n7 > 0) + 5)
                    r[prefix + 'rank'] = n7 / (1 + agg(n7))
                    r[prefix + 'newpop'] = n7 / (1 + agg(n7 * (age < 7)))
                    r[prefix + 'soldout'] = agg((x[7:14].sum(0) >= 16) & (n7 < 5)) / (agg(x[7:14].sum(0) >= 16) + 10)
            # Isolated or bulk launch (release phase/campaign)
            if s:
                g = np.clip(age, 0, 45)
                def tot(v): return np.bincount(g, v)[g].astype(np.float32)
                hit = (n7 > 1) & alive
                idx = self.groups['section'][ids] * 46 + g
                r['batch_size'] = tot(hit)
                r['batch_volume'] = tot(n7)
                r['batch_velocity'] = tot(n7) / (tot(hit) + 1)
                r['batch_frac'] = (n7 + .5) / (tot(n7) + 1)
                r['batch_peer'] = (tot(n7) - n7) / (tot(hit) + 1)
                r['batch_own'] = (n7 + .5) / (1 + r['batch_peer'])
                r['batch_section'] = np.bincount(idx, hit)[idx]
                r['batch_ratio'] = (tot(cz[1]) + 1) / (tot(cz[6]) + 2)
            h.update({f'ctx{s}_' + k:v for k, v in r.items()})
        return pd.DataFrame(h, dtype='float32')


def build(dates, a, panels):
    CONTEXT.mkdir(exist_ok=True)
    inst = Context(a, panels)
    start = time.monotonic()
    for i, t in enumerate(dates):
        ids = load(t, columns=['item']).item.to_numpy('int32')
        ts = inst.one(t, ids)
        ts.to_feather(CONTEXT / f'{t}.ftr')
        if i % 50 == 0: print('Context', i, ts.shape, '%.1fs' % (time.monotonic() - start))


def readctx(dates, cache=CACHE, pct=1, seed=0, extra=EXTRA):
    rng = np.random.default_rng(seed)
    frames = []
    for t in dates:
        x = load(t, cache)
        z = [x]
        if extra is not None:
            z.extend([pd.read_feather(extra / f'{t}_{i}.ftr') for i in [0, 1]])
        z.append(pd.read_feather(CONTEXT / f'{t}.ftr'))
        x = pd.concat(z, axis=1, copy=False)
        frames.append(sample(x, rng, pct))
    return pd.concat(frames, ignore_index=True, copy=False)
