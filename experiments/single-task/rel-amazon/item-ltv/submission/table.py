"""Load dated feature snapshots and attach static catalog attributes."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import numpy as np
import polars as pl
from meta import metadata

from features import feat_file

def load(t, train=True):
    z = pl.read_parquet(feat_file(t, train))
    return z

def combine(tables):
    x = pl.concat(tables, rechunk=True)
    meta, k = metadata()
    ids = x['pid'].to_numpy()
    z = {c:x[c].to_numpy() for c in x.columns}
    z.update({c:meta[c].to_numpy()[ids] for c in meta.columns})
    return z

def base(z):
    # prior rate smoothed over history, allowing for launch age
    d = np.maximum(1, z['age']+1)
    r = z['e48']*1.3+z['e25']*.36+z['e175']*.09
    r /= np.minimum(1, .12+.95*(1-np.exp(-d/50)))
    return np.maximum(1, r+.45)
