"""Helpers for sampling training snapshots."""
import numpy as np
import pandas as pd
from panel import day
from features import CACHE

# See Snapshots.labels. None of these variables are predictors.
OUTCOMES = ['y0', 'y1', 'yadj0', 'yadj1', 'ywk0', 'ywk1', 'yvol0', 'yvol1']


def cols(x):
    return [c for c in x if c not in OUTCOMES and c not in ('dt', 'item')]


def load(t, cache=CACHE, columns=None):
    return pd.read_feather(cache / f'{t}.ftr', columns=columns)


def okdate(t):
    # Abrupt closure and reopening of the entire physical sales channel.
    return not (day('2020-03-13') <= t <= day('2020-03-27') or
                day('2020-04-29') <= t <= day('2020-05-12'))


def sample(x, rng, pct):
    if pct == 1:
        return x
    # Thin the long tail, without taking the response into account.
    p = np.minimum(1, pct * (.4 + np.sqrt(.6 * x.n7 + .1 * x.n28)))
    return x.loc[rng.random(len(x)) < p]


def to_np(df, k):
    return df[k].to_numpy(dtype=np.float32)
