"""General-purpose features for items with a review history."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import numpy as np
import polars as pl
from rates import relative
from seasons import season_file
from table import load

from net import basic_cols


def warm_table(t, istrain, sampling='full', seed=0):
    z = pl.concat([load(t, istrain), pl.read_parquet(season_file(t, istrain))], how='horizontal')
    if sampling == 'catalog':
        return z
    if sampling == 'all':
        return z.filter(pl.col('age') >= 0)
    if sampling == 'focus':
        c = z['c91'].to_numpy()
        a = z['age'].to_numpy()
        rng = np.random.default_rng(seed+t)
        idx = (a >= 0)&((a<200)|(c >= 8)|(rng.random(len(a))<.32))
        return z.filter(idx)
    return z

def warm_features(z, traffic):
    z.update(relative(z, traffic))
    for key in ['author', 'series']:
        k = key+'_latest'
        z[k] = np.where(z[key+'_n']>0, z[k], -1.)
    return z

def warm_cols(z):
    return list(dict.fromkeys(basic_cols(z)+[c for c in z if c.startswith(('seas_', 'prev_'))]+list(z)[list(z).index('rc7'):]))
