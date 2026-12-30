"""Residual sales models with a channel-specific, traffic-normalized prior."""
import numpy as np
import pandas as pd
from learn import to_np
from panel import VOLUME


def enhance(x):
    z = {}
    for i in [0, 1]:
        c = f's{i}_'
        def v(key): return to_np(x, c + key)
        n, age = v('q7'), v('age')
        # Distinguish items just ramping up, including a few small preview orders.
        t = to_np(x, 'dow')
        p1, p3, p7, p14 = [v(k) for k in ('a1', 'pace3', 'pace7', 'pace14')]
        if i:
            # Online: short attention span and rapid loss of stock.
            q = .19 * p1 + .39 * p3 + .31 * p7 + .11 * p14
            young = np.select([age == 0, age == 1, age < 5], [np.where(t == 0, 1.55, 1.22), 1.09, 1.0], .92)
            q = q * 7 * .89 * young
        else:
            q = .19 * p3 + .49 * p7 + .32 * p14
            ramp = np.where(age < 5, 1.37, np.where(age < 11, 1.11, 1.))
            q = q * 7 * .92 * ramp
        # Mean paid price, stabilized with historical list price
        u = to_np(x, 'unit')
        price = (v('avg7') * n + u * 5) / (n + 5)
        z[f'p{i}'] = price * q
        z[f'prior{i}'] = q
        z[f'price{i}'] = price
        z[f'gap{i}'] = np.where(n > 0, (v('avg7') + 1) / (v('hip') + 1), 1)
        z[f'effective_age{i}'] = np.minimum(np.maximum(age, 0), 120)
        z[f'rate{i}'] = v('all') / (1 + np.maximum(age, 0))
        z[f'peakage{i}'] = v('peak') / (v('all') + 1)
        z[f'rat3_7_{i}'] = (p3 + .6) / (p7 + .6)
        z[f'rat7_14_{i}'] = (p7 + .4) / (p14 + .4)
        z[f'rat1_7_{i}'] = (p1 + 1) / (p7 + 1)
        z[f'rat1_3_{i}'] = (p1 + 1) / (p3 + 1)
        z[f'rat7_peak_{i}'] = (p7 + .25) / (v('peak') + .25)
        z[f'rat7_max_{i}'] = (p7 + .25) / (v('max7') + .25)
        z[f'full7_{i}'] = (v('bfull7') * n + 2) / (n + 2.5)
        z[f'fr7_{i}'] = (v('bfrac7') * n + 1) / (n + 1)
        if i:
            aligned = []
            for k in range(7):
                lag = v('a1') if k == 0 else v('zlag' + str(k))
                z['lagover' + str(k)] = (lag + 1) / (p7 + 1)
                aligned.append(lag)
            a = np.stack(aligned)
            b = v('a7')
            # Days with a sizeable fraction of peak demand
            z['sales_run'] = (a > (.29 * p7 + .5)).sum(0)
            z['hit_when'] = np.argmax(np.cumsum(a, 0) > .92 * b, axis=0)
            z['hit_since'] = np.argmax(a > (.49 * p7 + .25), axis=0)
            z['upswing'] = (p1 + p3 + .5) / (2 * a[3:].mean(0) + .5)
            z['abrupt'] = (p1 + .4) / (np.max(a[1:4], axis=0) + .4)
            z['last2max'] = (np.max(a[:2], axis=0) + .5) / (np.max(a[2:], axis=0) + .5)
            z['peakprev'] = np.maximum(v('qprev'), v('qprev2'))
            z['sig'] = b / (np.sqrt(b + 2) * np.sqrt(v('a28') + 1))
            # Day-zero bursts are very different on scheduled release days
            z['new_mon'] = (age == 0) & (t == 0)
            z['new_likely'] = ((v('q28') - v('q1') <= 2) & (age < 45) & (t < 4))
    z['prior'] = z['prior0'] + z['prior1']
    z['prior_sale'] = z['p0'] + z['p1']
    z['pshare'] = (z['p1'] + .4) / (z['prior_sale'] + 1)
    z['speed72'] = (z['prior'] + 1) / (x.adj7 + 1)
    z['hist0'] = to_np(x, 's0_vol7') / VOLUME[0]
    z['hist1'] = to_np(x, 's1_vol7') / VOLUME[1]
    z['drop3'] = np.minimum(to_np(x, 's0_rec'), to_np(x, 's1_rec')) / 7
    return pd.concat([x, pd.DataFrame(z, index=x.index, dtype='float32')], axis=1, copy=False)


def bias(x):
    # Model log((sales + unit price)/(prior sales + unit price)).
    unit = to_np(x, 'unit')
    return to_np(x, 'prior_sale') + unit, unit


def styleweight(x, reg):
    t = to_np(x, 'dt')
    if reg == 'all':
        return np.ones(len(x), np.float32)
    # Give more weight to similar retail seasons. Inventory turned over
    # especially rapidly in the spring and summer of 2020.
    r = np.where(t < 78, 1.45, np.where(t < 180, .8, np.where(t < 338, .32, 1.8)))
    # Downweight the largest promotions and disruptions (Black Friday,
    # mid-year clearance, spring lockdown ...).
    shocks = (((t >= 74) & (t <= 96)) | ((t >= 269) & (t <= 295)) |
              ((t >= 13) & (t <= 26)) | ((t >= 193) & (t <= 218)))
    return (r * np.where(shocks, .32, 1.)).astype(np.float32)
