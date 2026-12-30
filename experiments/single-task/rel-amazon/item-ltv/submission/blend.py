"""Combine the launch and ongoing-item specialists, and forecast the market."""
import numpy as np
import pandas as pd
from data import START


def season_factor(tr, t):
    # The reference volume for these models was a blend of five and thirteen
    # weeks, shrunk for the slowing growth of the books review stream. Modify
    # this with a small quarterly prior and the segment's relative seasonal
    # variation last year. In particular allow a partial recovery after the
    # end-of-year slump. No counts beyond the forecast origin are used.
    quarter = (START+pd.Timedelta(days=int(t))).quarter
    change = (1.035, .94, 1.005, .96)[quarter-1]
    y1 = tr.avg(t-365, 91)
    y2 = tr.avg(t-274, 91)
    ratio = (y2/y1)/(y2.sum()/y1.sum())
    # Discount the previous year's seasonal pattern if there was a
    # platform-wide rise or fall that dwarfed ordinary seasonal variation.
    strength = .67 * np.clip(.12/max(.12, abs(np.log(y2.sum()/y1.sum()))), .25, 1.)
    # Partially mean-revert a prolonged, anomalous holiday dip.
    if quarter == 1:
        dip = max(0., 1.-tr.avg(t, 35).sum()/tr.avg(t, 91).sum())
        change *= 1+.21*min(.3, dip)
    return change*np.clip(ratio, .86, 1.18)**strength


def seasonal_adjust(z, p, tr, t):
    a = z['age']
    q = z['c91']
    ids = z['pid']
    change = season_factor(tr, t)[tr.sg[ids]]
    size = np.log1p(p)
    elasticity = (.58+.58*((size-.4)/3.2).clip(0, 1))*(.62+.38*((a+1)/100).clip(0, 1))
    # A mild lifecycle calibration for the middle months vs the mature tail
    lift = .029*np.exp(-((a-169)/120)**2)
    lift -= .027*((a-160)/200).clip(0, 1)*((size-2)/2.5).clip(0, 1)
    return np.where(a<0, p, p*np.exp(elasticity*np.log(change)+lift))


def mix(z, preds):
    a = z['age'];q = z['c91']
    # weights on predictions in log-count space
    fast = (a<240)|(q >= 4)
    early = (a <= 365)&(a >= 0)
    trajectory = np.select([a <= 40, a<120, a<240], [.51, .64, .55], .41)*fast
    launch = np.select([a <= 40, a<100, a<200], [.32, .15, .06], 0.)*early
    panel = np.select([a<120, a<240], [.13, .21], .23)*fast
    stable = .14*(q >= 4)*(a >= 120)
    specialist = trajectory+launch+panel+stable
    def take(name, mask):
        return np.log(np.maximum(1, np.where(mask, preds[name], 1.)))
    y = (1-specialist)*take('general', a >= 0)+trajectory*take('trajectory', fast)+panel*take('panel', fast)+launch*take('launch', early)+stable*take('stable', (q >= 4)&(a >= 120))
    return np.where(a<0, preds['cold'], np.exp(y))
