"""A separate hurdle model for articles with no recorded sale in the history.
The model estimates when styles launch from recent launch patterns in the
catalog, and how much they sell conditional on a launch.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
import lightgbm as lgb
from panel import articles, N


def grouped(a, keys):
    g = a.groupby(keys, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int32)
    return g


def window_order(g, code, halfwidth):
    order = np.lexsort((code, g))
    pos = np.empty(len(g), np.int32)
    pos[order] = np.arange(len(g))
    start = np.searchsorted(g[order], g)
    end = np.searchsorted(g[order], g, side='right')
    return order, np.maximum(start, pos - halfwidth), np.minimum(end, pos + halfwidth + 1)


class Launch:
    def __init__(self, a, first, n, sale):
        self.a = a
        self.static = articles(a)
        self.pc = a.product_code.to_numpy()
        self.first = first
        self.n = n
        self.sale = sale
        words = a.prod_name.fillna('').str.lower().str.replace('[^a-z0-9 ]', ' ', regex=True).str.split()
        def codes(s): return pd.factorize(s.fillna(''))[0]
        codefeatures = {'prod':grouped(a, 'product_code'), 'name':codes(a.prod_name), 'desc':codes(a.detail_desc), 'w0':codes(words.str[0]), 'w1':codes(words.str[1]), 'we':codes(words.str[-1])}
        self.groups = {**codefeatures, 'dep':grouped(a, 'department_no'), 'sec':grouped(a, 'section_no'), 'sty':grouped(a, ['product_type_no', 'index_code']), 'typ':grouped(a, 'product_type_no'), 'col':grouped(a, 'colour_group_code')}
        self.windows = {}
        for g, k, rads in [('sec', self.groups['sec'], [5, 24, 80]), ('dep', self.groups['dep'], [9, 70]), ('col', self.groups['sty'], [12]), ('glob', np.zeros(N, dtype=np.int32), [8, 40, 360, 1250])]:
            for r in rads:
                self.windows[g + str(r)] = window_order(k, self.pc, r)

    def snapshot(self, t, ids):
        age = np.where(self.first <= t, t - self.first, 999)
        n7 = self.n[t - 6:t + 1].sum(0)
        n28 = self.n[t - 27:t + 1].sum(0)
        y28 = self.sale[t - 27:t + 1].sum(0) / 590
        y7 = self.sale[t - 6:t + 1].sum(0) / 590
        released = (age < 28)
        ix = self.pc[released]
        cut = np.percentile(ix, 95)
        v = self.pc[ids]
        h = {k:s.to_numpy()[ids] for k, s in self.static.items()}
        h['pc_rank'] = np.searchsorted(np.sort(ix), v) / len(ix)
        h['pc_gap'] = np.arcsinh((v - cut) / 20000.)
        h['later_variant'] = h['prod_variants'] - h['variant'] - 1
        look = {f'l{k}':age < k for k in (1, 3, 7, 14, 28, 84, 999)}
        look.update(act=n7 > 0, qty=n28, value=y28, week=y7, young=y28 * released)
        for key, g in self.groups.items():
            gi = g[ids]
            total = np.bincount(g)[gi]
            h[key + '_all'] = total
            def agg(u): return np.bincount(g, u)[gi]
            for k, u in look.items():
                b = agg(u)
                h[key + '_' + k] = b if key in ['prod', 'name', 'desc'] else b / total
            recent = np.full(g.max() + 1, 999)
            np.minimum.at(recent, g, age)
            h[key + '_rec'] = recent[gi]
            h[key + '_unit'] = agg(y28) / (agg(n28) + .1)
            h[key + '_intro'] = (agg(y28 * released) + .2) / (agg(released) + 1)
            h[key + '_vel'] = agg(y7) / (agg(n7 > 0) + 1)
            h[key + '_trend'] = (agg(y7) + 1) / (agg(y28) + 4)
        for key, (order, b, e) in self.windows.items():
            lo, hi = b[ids], e[ids]
            def region(x):
                tmp = np.concatenate(([0.], np.cumsum(x[order], dtype=np.float64)))
                return (tmp[hi] - tmp[lo]) / (hi - lo)
            for k in ('l3', 'l7', 'l14', 'l28', 'l84', 'l999', 'act', 'week', 'young'):
                h[key + '_' + k] = region(look[k])
            h[key + '_range'] = np.log1p(self.pc[order[hi - 1]] - self.pc[order[lo]])
        return pd.DataFrame(h, dtype='float32')

    def training(self, t):
        ls = []
        targets = []
        elapsed = []
        for a in range(t - 7, 27, -7):
            # Learn features that distinguish an imminent launch from a
            # later release in a four-week block, with fully observed outcomes.
            mask = (self.first > a) & (self.first <= a + (28 if a <= t - 28 else 7))
            ids = np.flatnonzero(mask)
            df = self.snapshot(a, ids)
            ls.append(df)
            targets.append(self.sale[a + 1:a + 8, ids].sum(0) / 590)
            elapsed.append(np.full(len(ids), t - a, np.int32))
        return pd.concat(ls, ignore_index=True), np.concatenate(targets), np.concatenate(elapsed)

    def fit(self, t, seed=0):
        data, y, elapsed = self.training(t)
        pos = y > 0
        self.priority = []
        for delay, leaves in [(0, 13), (1, 25)]:
            mask = elapsed >= 28
            model = lgb.LGBMClassifier(n_estimators=85, num_leaves=leaves, max_depth=7, min_child_samples=95,
                    learning_rate=.061, reg_lambda=4., verbosity=-1, n_jobs=6, random_state=seed + delay,
                    subsample=.8, subsample_freq=1, colsample_bytree=.66, max_bin=100)
            model.fit(data[mask], pos[mask])
            self.priority.append(model)
        self.spending = {}
        for quant in (.07, .18, .3, .44, .55):
            model = lgb.LGBMRegressor(objective='quantile', alpha=quant, n_estimators=115, num_leaves=18,
                    min_child_samples=70, reg_lambda=3, learning_rate=.060, colsample_bytree=.77,
                    subsample=.85, subsample_freq=1, max_bin=100, random_state=seed + 11, n_jobs=6, verbosity=-1)
            model.fit(data[pos], np.log(y[pos].clip(.004)), sample_weight=np.where(elapsed[pos] < 60, 1.8, 1.))
            self.spending[quant] = model
        return self

    def predict_parts(self, t):
        ids = np.flatnonzero(self.first > t)
        f = self.snapshot(t, ids)
        z = np.mean([m.predict(f, raw_score=True) for m in self.priority], axis=0)
        q = np.stack([m.predict(f) for m in self.spending.values()])
        return ids, f, z, q

    def predict(self, t):
        ids, _, z, q = self.predict_parts(t)
        # Project the trailing weekly number of introductions into the cohort
        # of recent designs, using product_code as a rough design vintage.
        pc = self.pc
        weeks = (t - self.first) // 7
        floor = np.quantile(pc[(weeks >= 0) & (weeks < 6)], .24)
        recent = pc >= floor
        eligible = recent[ids]
        if not eligible.any():
            return ids, np.zeros(len(ids))
        launches = sum(w * np.sum(recent & (weeks == j))
                       for j, w in enumerate([.35, .27, .20, .11, .07]))
        prior = np.clip(launches / eligible.sum(), .001, .8)
        score = .95 * z + .16 * q[2]
        prob = expit(score - score[eligible].mean() + logit(prior)) * eligible
        return ids, self.demand(prob, q)

    def demand(self, prob, q):
        # CDF has an atom at zero with mass 1-p. Thus among the positive
        # outcomes, the desired quantile is (p-0.5)/p if p>0.5.
        alpha = 1 - .5 / prob.clip(.001, 1)
        levels = np.array(list(self.spending.keys()))
        idx = np.clip(np.searchsorted(levels, alpha) - 1, 0, len(levels) - 2)
        blend = ((alpha - levels[idx]) / (levels[idx + 1] - levels[idx])).clip(-.55, 1.)
        p = np.arange(len(alpha))
        q = np.sort(q, axis=0)
        y = np.exp(q[idx, p] * (1. - blend) + q[idx + 1, p] * blend)
        return np.where(alpha > 0, y, 0.)
