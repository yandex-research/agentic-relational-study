"""Discrete-time, competing-risks model of the next visit.

Every event (a shopping day) is a possible forecast origin. Given its
history we predict thirteen hazards for the time to the *next* event. There
are several mutually exclusive causes, e.g. an in-store reorder versus an
online purchase of new, non-discounted products. Working with the hazards
lets us use all shopping days, not only the last one before each Monday.
"""
import numpy as np
import torch
from torch.nn import functional as F


def gpu(x, dtype=None):
    x = np.asarray(x)
    if not x.flags.writeable:
        x = x.copy()
    return torch.as_tensor(x, device='cuda', dtype=dtype)


def segment(s, kind):
    """Alternative partitions of ordinary purchases, for model diversity."""
    price = s['pr'].to_numpy()
    discount = s['disc'].to_numpy()       # vs highest price observed for the SKU
    clearance = s['clearance'].to_numpy()
    kids = s['kids'].to_numpy()
    swim = s['swim'].to_numpy()
    age = s['sku_age'].to_numpy()         # log age of the articles
    if kind == 'basic':
        return np.select([discount >= .24, price >= 1995], [1, 2], default=0)
    if kind == 'swim':
        return np.select([swim > .1, discount >= .25, price >= 1995, kids >= .25],
                         [1, 2, 3, 4], default=0)
    if kind == 'cross':
        mens = s['mens'].to_numpy()
        g = np.select([swim > .1, kids >= .3, mens >= .5, price > 2100],
                      [1, 2, 3, 4], default=0)
        return g + (discount >= .24) * 5
    if kind == 'trend':
        return np.select([clearance > .5, discount > .18, price >= 2195, age < 3., kids >= .5],
                         [1, 2, 3, 4, 5], default=0)
    if kind == 'tier':
        return np.select([discount >= .3, (clearance > .5) | (discount >= .17),
                          swim > .15, kids > .35, age < 2.8, price >= 2100, price < 1100],
                         [1, 2, 3, 4, 5, 6, 7], default=0)
    if kind == 'price':
        return np.select([discount >= .3, discount >= .14, price >= 2400,
                          price >= 1650, price >= 1150], [1, 2, 3, 4, 5], default=0)
    raise ValueError(kind)


def cohort_shift(day, web, gap, cause, end):
    """Training-only nuisance offset: online reorders in particular can be
    shifted in time for a whole cohort of orders (e.g. delivery delays).
    Estimate deviations from typical delay/channel/weekday-specific rates.
    Uses only training outcomes whose observation windows are complete.
    """
    cohort = 2 * day + web
    keep = gap <= 13
    code = (cohort[keep] * 13 + gap[keep] - 1) * 4 + cause[keep]
    count = np.bincount(code, minlength=(end + 1)*2*13*4).reshape(-1, 2, 13, 4)
    visits = np.bincount(cohort, minlength=(end + 1)*2).reshape(-1, 2)
    no_sale = visits[:, :, None, None] - count.sum(3, keepdims=True).cumsum(2)
    d = np.arange(end + 1)
    complete = d[:, None, None, None] + np.arange(1, 14)[None, None, :, None] <= end
    weight = (.32 + .68 * np.exp((d-end)/60))[:, None, None, None]
    weight *= (d[:, None, None, None] >= 10)
    weight = weight * complete

    def weekdays(x):
        return np.stack([x[i::7].sum(0) for i in range(7)])

    rate = (weekdays(count * weight) + 1) / (weekdays(no_sale * weight) + 100)
    expected = no_sale * rate[d % 7]
    return np.log((count + 6) / (expected + 6))


def calendar_offset(day, web, gap, cause, end, offset, cohort):
    """Adjust the training likelihood, not the input features, for rapidly
    varying channel volumes (holidays, lockdown etc.). At inference we assume
    typical demand, retaining learned day-of-week effects.
    """
    sales = np.bincount(2*day + web, minlength=2*(end+1)).reshape(-1, 2)
    typical = np.array([np.maximum(1, sales[i::7]).mean(0) for i in range(7)])
    typical = typical / typical.mean(0) * np.array([34500, 54000]) / 7.
    x = np.log(np.maximum(1, sales) / typical[np.arange(len(sales)) % 7]) * offset
    # Columns: ordinary store, ordinary web, same-product store, same-product web
    x = np.concatenate([x, x*.8], axis=1)
    grid = np.arange(end+1)[:, None] + np.arange(1, 14)
    bias = np.stack([x[grid.clip(max=end)]]*2, axis=1)
    if cohort:
        empirical = cohort_shift(day, web, gap, cause, end)
        blend = np.array([0., 0., cohort*.25, cohort])
        bias = bias * (1-blend) + empirical * blend
    return bias.astype('f')


def market_offsets(day, web, seg, end, window, trend):
    """Compute exposure offsets for purchase segments.

    The counts are computed from the transaction history, never from queries.
    Use the realized daily mix for the training likelihood, and forecast the
    mix at inference from trailing sales. This helps e.g. when clearance items
    give way to new season styles.
    """
    n = int(seg.max()) + 1
    code = (day * 2 + web) * n + seg
    vol = np.bincount(code, minlength=(end+1)*2*n).reshape(-1, 2, n)
    ref = vol[7:].sum(0).astype(float)
    ref /= ref.sum(1, keepdims=True)
    assert (ref > 0).all()
    share = (vol + 80*ref) / (vol.sum(2, keepdims=True) + 80.)

    def shifts(fraction):
        # 0/1 = segment zero, 2/3 = reorders (independent of market mix),
        # 4/5 = segment one, 6/7 = segment two, etc.
        z = np.log(np.maximum(fraction / ref, .03))
        zero = z[:, :, 0]
        return np.concatenate([zero, np.zeros_like(zero),
                               z[:, :, 1:].transpose(0, 2, 1).reshape(len(z), -1)], axis=1)

    now = vol[-window:].sum(0) + 200*ref
    old = vol[-2*window:-window].sum(0) + 200*ref
    now /= now.sum(1, keepdims=True)
    old /= old.sum(1, keepdims=True)
    forecast = now * np.clip(now / old, .65, 1.5)**trend
    forecast /= forecast.sum(1, keepdims=True)
    return shifts(share), shifts(forecast[None])[0]


class Objective:
    def __init__(self, e, s, end, *, mark='style', kind=None, offset=.8, cohort=0.,
                 mix=1., adapt=1., window=9, trend=0., auxch=.7, auxweek=1.):
        self.end = end
        self.auxch = auxch
        self.auxweek = auxweek
        day = e['day'].to_numpy()
        cid = e['cid'].to_numpy()
        web = (s['web'].to_numpy() >= .5).astype('i')
        assert day.max() == end
        # Consecutive rows for the same customer are successive shopping days.
        # No next event in the snapshot => right censor, not a negative label.
        same = np.r_[cid[1:] == cid[:-1], False]
        gap = np.where(same, np.roll(day, -1) - day, 1000)
        reorder = (s['last_'+mark].to_numpy() > 0).astype('i')
        cause = np.where(same, np.roll(web + 2*reorder, -1), 0)
        bias = calendar_offset(day, web, gap, cause, end, offset, cohort)
        inference = np.zeros(4)
        if kind is not None:
            seg = segment(s, kind)
            shifts, inference = market_offsets(day, web, seg, end, window, trend)
            inference *= adapt
            code = 2 * np.where(seg == 0, 0, seg+1)
            cause = cause + np.where(same & (cause < 2), np.roll(code, -1), 0)
            grid = np.arange(end+1)[:, None] + np.arange(1, 14)
            bias = np.concatenate([bias] + [bias[:, :, :, :2]] * int(seg.max()), axis=-1)
            bias += mix * shifts[grid.clip(max=end)][:, None].astype('f')
        self.channels = len(inference)
        self.forecast = gpu(inference, torch.float32)
        self.bias = gpu(bias, torch.float32)
        self.day = gpu(day, torch.long)
        self.dw = self.day % 7
        self.web = gpu(web, torch.long)
        self.cause = gpu(cause, torch.long)
        self.gap = gpu(gap, torch.long)
        self.lags = gpu(np.arange(1, 14), torch.long)
        self.week = gpu(np.arange(7), torch.long)

    def loss(self, raw, idx):
        """Censored marked survival likelihood plus direct weekly supervision."""
        day = self.day[idx]
        available = self.end - day
        gap = self.gap[idx]
        logits = raw + self.bias[day, self.web[idx]]
        delta = gap[:, None] - self.lags
        # Each cause has logit relative to 'no purchase', whose logit is 0.
        total = torch.logsumexp(logits, dim=2)
        neg_log_survival = F.softplus(total)
        actual = self.cause[idx, None, None].expand(-1, 13, 1)
        selected = logits.gather(2, actual).squeeze(2)
        at_risk = (self.lags <= available[:, None]) & (delta >= 0)
        event_score = (1-self.auxch)*total + self.auxch*selected
        nll = ((neg_log_survival - (delta == 0)*event_score) * at_risk).sum(1)

        # For each possible recency 0..6: did this customer buy again in
        # the following week, conditional on surviving up to that recency?
        h = neg_log_survival.unfold(1, 7, 1).sum(-1)
        inside = gap[:, None] - self.week
        mask = (inside > 0) & (self.week + 7 <= available[:, None])
        yes = -torch.log((-torch.expm1(-h)).clamp_min(1.e-9))
        weekly = torch.where(inside <= 7, yes, h)
        return (nll + self.auxweek * (weekly * mask).sum(1) / 7.).mean()

    def predict(self, raw, idx):
        # Query cutoffs are Mondays (day % 7 == 2). For recency r,
        # P(churn) = S(r+7) / S(r), a product of seven survival factors.
        rec = (2-self.dw[idx]) % 7
        hazard = F.softplus(torch.logsumexp(raw + self.forecast, dim=2))
        return torch.exp(-hazard.gather(1, rec[:, None]+self.week).sum(1))
