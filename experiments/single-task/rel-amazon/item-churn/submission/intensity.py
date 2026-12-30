"""Rates measured in units of platform review volume, and lifecycle statistics."""
import numpy as np
from context import reduction


def intensity_features(aux, t):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    N = aux['cnt']
    n = len(N)
    ix = aux['start']
    end = aux['end'] - 1
    ok = N > 0
    sm = reduction(aux)
    age = t - d
    A = age[ix]
    R = age[end]
    since = d - d[ix][p]
    F = {}
    # Model the changing rate of reviewing on the platform using reviews of established products.
    # The clock for the current snapshot is calibrated using only its past.
    signal = np.bincount(d, weights=.3 + .7*(since >= 365), minlength=t + 1)
    rate = signal/np.maximum(np.mean(signal[-137:]), 1)
    clock = np.maximum(rate, .025)[::-1].cumsum()[::-1]
    ar = clock[d] - rate[d]*.5
    F.update(eage=ar[ix], erec=ar[end], erate=(N + .5)/(ar[ix] + 60), eprior=(np.maximum(N - 1, 0) + .5)/(ar[ix] + 60))
    for i in [1, 2, 4, 8, 16]:
        lag = np.where(N > i, age[end - i], t + 1)
        F[f'lag_ratio{i}'] = (lag + 5)/(A + 15)
        F[f'el{i}'] = np.where(N > i, ar[end - i], t + 1)
        F[f'firstspan{i}'] = np.where(N > i, A - age[np.minimum(ix + i, len(age) - 1)], t + 1)
    # Counts of distinct active days, monitor concentrated vs regular activity
    gap = np.diff(d, prepend=d[0])
    gap[ix] = 20000
    new_day = gap > 0
    F['active_days'] = sm(new_day)
    F['repeat_frac'] = 1 - F['active_days']/np.maximum(N, 1)
    for w in [1, 7, 30, 91, 180]:
        regular = gap >= w
        F[f'isolated{w}'] = sm(regular)
        F[f'isolated{w}prop'] = sm(regular)/np.maximum(N, 1)
        F[f'iso{w}yr'] = sm(regular & (age < 365))
    # Product bursts in sliding windows and by first publication date
    for w in [7, 30, 91, 365]:
        launch = since < w
        cnt = sm(launch)
        last = sm(age < w)
        F[f'launch{w}'] = cnt
        F[f'launch{w}prop'] = cnt/np.maximum(N, 1)
        F[f'post{w}'] = N - cnt
        F[f'launch{w}v'] = sm(launch*v)/np.maximum(cnt, 1)
        F[f'post{w}v'] = sm((~launch)*v)/np.maximum(N - cnt, 1)
        F[f'next{w}gap'] = np.minimum.reduceat(np.where(~launch, since, t + 1), ix)
        F[f'launch{w}rel'] = (last + .5)/(cnt + .5)
        F[f'post{w}rate'] = (N - cnt + .75)/(np.maximum(A - w, 0) + 60)
        F[f'logtime{w}'] = sm(np.log1p(age/w))/np.maximum(N, 1)
        F[f'invtime{w}'] = sm(w/(age + w))
        F[f'acttime{w}'] = sm((age < w) & new_day)
    for w in [30, 100, 250, 450, 900]:
        eff = np.exp(-ar/w).astype('f')
        raw = np.exp(-np.arange(t + 1)/w).astype('f')[age]
        e = sm(eff)
        c = sm(raw)
        active = sm(raw*new_day)
        # Compensators for exponential intensity estimators: adjust also for exposure time since launch.
        norm = (1 - np.exp(-ar[ix]/w))*w
        norm2 = np.cumsum(rate[::-1]*np.exp(-np.arange(t + 1)/w))[A]
        F.update({f'eff{w}':e, f'efv{w}':sm(eff*v), f'efactive{w}':sm(eff*new_day),
              f'efrate{w}':(e + .5)/(norm + 30), f'efrate_raw{w}':(c + .5)/(norm2 + 30),
              f'efpost{w}':(e - eff[ix] + .5)/(norm + 30), f'active{w}':active,
              f'rate_active{w}':(active + .5)/(norm2 + 30), f'e_verified{w}':(sm(eff*v) + .5)/(e + 1),
              f'e_rating{w}':(sm(eff*r) + 4.4)/(e + 1), f'eff_conc{w}':e/(N + 1),
              f'e_mean{w}':sm(eff*ar)/(e + .01)})
    for w in [30, 100, 250]:
        F[f'growth{w}'] = (F[f'eff{w}'] + .2)/(F['eff900'] + .6)
        F[f'growv{w}'] = (F[f'efv{w}'] + .2)/(F['efv900'] + .6)
    # Intensity compensation for typical book decay following a launch.
    delta = np.arange(t + 1)
    for k in [.5, 1.]:
        power = (1/(delta + 15.0))**k
        upcoming = np.convolve(np.r_[power, (1/(t + 16. + np.arange(91)))**k], np.ones(91), 'valid')[1:]
        for w in [120, 400, 2000]:
            denom = np.convolve(rate[::-1]*np.exp(-delta/w), power)[:t + 1]
            F[f'power{k*10:g}_{w}'] = (sm(np.exp(-delta/w).astype('f')[age]) + .25)*upcoming[A]/(denom[A] + 7*power[A])
    return F
