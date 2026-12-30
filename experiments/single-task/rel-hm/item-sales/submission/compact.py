"""Quantile regression on log velocities and prices, trends and shopper mix."""
import numpy as np
import torch
from net import tt, norm
from stable import styleweight, bias


def inputs(x, extended):
    log = 'unit prior n7 n28 age rec prod_variants'.split()
    raw = 'is_black baby men share7 disc share28 vintage_pct prod_share prod_variants'.split()
    for s in (0, 1):
        c = f's{s}_'
        log += [c + k for k in ('age rec q7 a1 a2 a3 a5 a7 a14 a28 qprev peak max7 '
                              'gap3 prevrec pace3 pace7').split()]
        raw += [c + k for k in ('cv7 pkrel7 pkrel21 days28 days7 rel28 rel7 mom1_7 '
                              'mom2_10 mom3_7 mom7_28 mean_day7 disp7').split()]
        raw += [f'rat{p}_{s}' for p in ['3_7', '7_14', '1_7', '1_3']]
        for k in ['dupe', 'frac', 'alone', 'othernew', 'logsize']:
            raw += [c + f'b{k}{j}' for j in (2, 7, 28)]
        if s == 1:
            log += [c + 'zlag' + str(k) for k in range(1, 7)]
            raw += ['hit_when', 'hit_since', 'sales_run', 'new_mon', 'new_likely']
            log += ['prod_1otha7', 'prod_1othq1', 'prod_0otha7']
    log += ('ctx1_cv28 ctx1_age8 ctx1_lagto7 ctx1_section_rank ctx1_section_pop '
            'ctx1_dep_pop ctx1_dep_pop3 ctx1_duration28i95 ctx1_peak214 ctx1_batch_size '
            'ctx1_activity7i90 ctx0_section_pop ctx0_age8').split()
    raw += ('ctx1_dep_rel1 ctx1_dep_rel3 ctx1_type_rel1 ctx1_type_rel3 ctx1_section_depth '
            'ctx1_section_launches ctx1_season_launches ctx0_season_launches '
            'ctx1_season_d1 ctx0_season_d1 ctx1_season_week ctx0_season_week ctx1_type_week').split()
    if extended:
        raw += ['ext1_' + k + str(j) for k in ('depsolo', 'depdup', 'exchg', 'multi', 'popular',
                'activity', 'busy', 'otherdup', 'sized', 'rep3', 'discount', 'new', 'today', 'promo')
                for j in (3, 28)]

    def stack(cols):
        return tt(np.stack([x[k].to_numpy(dtype=np.float32) for k in cols], 1))
    l = torch.log1p(stack(log).clamp_min(-.5))
    r = stack(raw)
    # Replace -1 (no transactions in a window) by rough priors for buyer averages.
    prior = {'frac':.9, 'dupe':.1, 'alone':.13, 'logsize':1.4, 'othernew':.12}
    fill = tt([prior.get(c[4:].rstrip('0123456789'), -1) if c.startswith(('s0_b', 's1_b'))
               else -1 for c in raw])
    r = torch.where(r == -1, fill, r)
    feats = [l, r]
    for c in ['s1_age', 's0_age']:
        a = tt(x[c].to_numpy())[:, None]
        feats.extend([(a == 0).float(), (a < 0).float(), ((a < 6) & (a >= 0)).float()])
    return torch.cat(feats, dim=1)


class SmallData:
    def __init__(self, train, test, y, extended=True):
        self.a = inputs(train, extended)
        self.b = inputs(test, extended)
        norm(self.a, self.b)
        self.quantiles = tt([.17, .30, .40, .48, .50, .52, .60, .70, .83])[None, :]
        self.n_out = 9
        sc, c = bias(train)
        self.y = tt(np.log((y + c) / sc))[:, None]
        w = (train.base.to_numpy() + .9)**.43 * np.clip(train.unit.to_numpy() / 16, .33, 4)**.38
        w *= styleweight(train, 'season')
        self.w = tt(w / w.mean())[:, None]
        self.s, self.c = bias(test)

    def loss(self, z, i):
        diff = self.y[i] - z
        # Pinball loss with a smooth approximation to the absolute value.
        loss = (self.quantiles - .5) * diff + .5 * torch.sqrt(diff.square() + .055**2)
        return (self.w[i] * loss).mean()

    def predict(self, yhat):
        z = yhat[:, 3:6].mean(1)
        return np.maximum(0, (np.exp(z) * self.s - self.c) / 590)
