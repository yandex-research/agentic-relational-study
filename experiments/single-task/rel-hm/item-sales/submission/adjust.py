"""Short term market calibration and point forecast postprocessing."""
import numpy as np
import pandas as pd
from panel import START, VOLUME
from context import season_group


def conditions(a, ps, t):
    g = season_group(a)
    agg = []
    for i, p in enumerate(ps):
        n = p['n'][max(0, t - 20):t + 1]
        v = n.sum(1)
        summer = n[:, np.isin(g, [3, 4])].sum(1) / np.maximum(1, v)
        winter = n[:, np.isin(g, [0, 1])].sum(1) / np.maximum(1, v)
        agg.append(np.stack([v, summer, winter], axis=1))
    return np.stack(agg)


def opportunity(hist, t):
    # Broad shift of demand from heavy to warm-weather clothing, or vice versa.
    def warmth(s, n):
        v = hist[s, :, 1:]
        change = (v[-n:].mean(0) + .004) / (v[-7:].mean(0) + .004)
        return np.log(change[0] / change[1])
    heat = .43 * warmth(0, 1) + .30 * warmth(0, 3) + .16 * warmth(1, 1) + .11 * warmth(1, 3)
    heat = np.sign(heat) * np.clip(abs(heat) - .065, 0, .33)
    # Shrink abnormal traffic weeks towards standard levels. Use a mild
    # pay-cycle effect, and a negative physical-store response to heat spikes.
    v = hist[:, :, 0]
    center = np.median(v[:, -14:], 1, keepdims=True)
    v = np.minimum(v, 2.1 * center)
    traffic = (.82 * v[:, -7:].sum(1) + .18 * v[:, -14:-7].sum(1)) / VOLUME
    volume = np.clip(traffic, [.7, .74], [1.5, 1.3])**np.array([.78, .65])
    dates = START + pd.to_timedelta(t + np.arange(-6, 8), unit='d')
    pay = (dates.day >= 24) & (dates.day <= 29)
    volume *= np.exp(np.array([.08, .054]) * (pay[7:].mean() - pay[:7].mean()))
    volume *= np.exp(np.array([-.31, -.17]) * heat)
    return volume, heat


def market(x, g, hist, t, volume=True, warm=True):
    v, h = opportunity(hist, t)
    if not volume: v = np.ones(2)
    if not warm: h = 0.
    s = (x.base1.to_numpy() + .4) / (x.base.to_numpy() + .8)
    power = np.array([-1., -.9, -.36, 1.45, .87, .10, 0., 0.])[g[x.item.to_numpy('int32')]]
    # Demand for transitional apparel is more responsive in-store.
    climate = np.exp((.42 - .16 * s) * power * h)
    return ((1. - s) * v[0] + s * v[1]) * climate


def intro(x):
    q = x.s1_q1.to_numpy()
    u = (x.s1_age.to_numpy() == 0) & (x.s0_q7.to_numpy() <= 2) & (x.baby.to_numpy() < 1) & (x.men.to_numpy() < 1)
    return np.where(u, 1 + .65 * np.clip((5. - q) / 4, 0, 1), 1.)


def finish(x, pr, rounding=.82):
    unit = x.unit.to_numpy() / 590.
    z = np.maximum(pr, 0) / unit
    r = np.where(z < .42, 0., np.maximum(1., np.round(z)))
    weight = np.where(z < .2, 1., rounding * np.clip((4. - z) / 2., 0, 1))
    return (z + weight * (r - z)) * unit


def postprocess(x, pr, season, hist, t):
    # Channel mix of the short-run prior. Market figures are based only on
    # the dated transaction table, never on a set of requested items.
    vol = market(x, season, hist, t, warm=False)
    temp = market(x, season, hist, t, volume=False)
    store = (x.base0.to_numpy() + .4) / (x.base.to_numpy() + .8)
    # Global forecast, and a little less store traffic for mature lines.
    mature = x.age.to_numpy() > 20
    factor = vol**.72 * temp**1.18 * (1. - .037 * store * mature)
    # Damp very small forecasts slightly, unless the product just launched.
    q = pr * 590 / x.unit.to_numpy()
    factor *= 1. - .034 * mature * np.clip((23. - q) / 16, 0, 1)
    # First day of an online release; also handle small previews followed
    # by a burst of activity, and new items still rolling out to stores.
    factor *= intro(x)
    now = x.s1_q1.to_numpy()
    burst = (x.s1_age.to_numpy() >= 3) & (now >= 3) & (x.s1_q28.to_numpy() < 2 * now)
    early = ((x.s1_age.to_numpy() < 0) & (x.s0_age.to_numpy() < 18) & (x.s0_q7.to_numpy() <= 10)
             & (x.baby.to_numpy() < 1) & (x.men.to_numpy() < 1))
    factor *= 1. + .21 * burst + .18 * early
    return finish(x, pr * factor)
