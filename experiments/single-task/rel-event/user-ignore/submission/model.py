"""Small supervised corrections to the probabilistic count model."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from features import BASIC, RICH, features
from history import WEEK, DAY

# Offset, in days before the last possible 7-day training window, and
# weight. Each individual fit gets a series of non-overlapping weeks.
SCHEDULE = [(0, .50), (1, .30), (3, .20)]
START = pd.Timestamp('2012-07-26')


def residual(train, test, cols, threshold, scale=.1):
    """Logistic ridge with an offset and market x week nuisance effects.

    Weekly target prevalence can change sharply in one city because of
    an individual event. Let each market-week have its own random
    intercept and slope in training, so these changes are not attributed
    entirely to profile features. Use zero random effects at inference.
    """
    x = train[cols].to_numpy()
    mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), .001)
    x = scale * np.clip((x - mu) / sd, -5, 5)
    xp = scale * np.clip((test[cols].to_numpy() - mu) / sd, -5, 5)
    y = (train.n_inv.to_numpy() >= threshold).astype(float)
    group, levels = pd.factorize(pd.MultiIndex.from_frame(train[['date', 'market']]))
    m, p = len(levels), x.shape[1]
    # Auxiliary ordinal tasks use approximate offsets at different cut
    # points. We transfer the residual, not the threshold or prevalence.
    slope, shift = {2: (.84, 1.), 3: (1., 0.), 5: (1.2, -1.3)}[threshold]
    z0 = slope * train.prior.to_numpy() + shift
    h = .15 * np.clip(z0 + 1., -4., 4.)

    def objective(b):
        z = z0 + x @ b[:p] + .3 * b[p] + b[p + 1 + group] + h * b[p + 1 + m + group]
        loss = np.sum(np.logaddexp(0., z) - z * y) + .5 * b.dot(b)
        err = expit(z) - y
        grad = np.r_[x.T @ err, .3 * err.sum(), np.bincount(group, err), np.bincount(group, h * err)]
        return loss, grad + b

    opt = minimize(objective, np.zeros(p + 1 + 2 * m), method='L-BFGS-B', jac=True,
                   options={'maxiter': 180, 'ftol': 1.e-10})
    return xp @ opt.x[:p] + .3 * opt.x[p]


def series(db, end, cache=None):
    """Each training row has its own historical feature cutoff."""
    data = []
    for t in pd.date_range(end, START, freq=-WEEK):
        if cache is not None and t in cache:
            data.append(cache[t])
            continue
        y = db.examples(t)
        x = features(db.upto(t)).loc[y.index].copy()
        x['date'] = t
        x['n_inv'] = y
        data.append(x)
        if cache is not None:
            cache[t] = x
    return pd.concat(data[::-1], ignore_index=True)


def scores(db, cutoff, cache=None, detail=False):
    """Compute scores for *all* users as of cutoff, without reading queries."""
    test = features(db.upto(cutoff))
    base = test.prior.to_numpy()
    updates = np.zeros(len(test))
    for lag, weight in SCHEDULE:
        train = series(db, cutoff - WEEK - lag * DAY, cache)
        assert train.date.max() + WEEK <= cutoff
        # The higher threshold is useful for distinguishing people with
        # persistently high invitation rates from one-off recipients.
        basic = .10 * residual(train, test, BASIC, 2) + .12 * residual(train, test, BASIC, 3)
        rich = .14 * residual(train, test, RICH, 3) + .32 * residual(train, test, RICH, 5)
        updates += weight * (basic + rich)
    # Attenuate personal corrections for sparse histories and when much
    # of the prior probability is associated with a one-off campaign.
    trust = .20 + .50 * test.regular.to_numpy() + .30 * expit(test.freq.to_numpy())
    combined = (base + .105 * test.profile.to_numpy() + .12 * test.trend.to_numpy()
                + trust * updates)
    prob = expit(combined)
    if detail:
        return pd.DataFrame({'decayed_count': test.freq, 'count_model': expit(base),
                             'with_profile': expit(base + .105 * test.profile),
                             'final': prob}, index=test.index)
    return prob
