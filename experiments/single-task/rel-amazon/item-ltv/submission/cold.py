"""Metadata and prior-release features for never-reviewed items."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import numpy as np
import polars as pl
from table import load
from releases import launch_file
from net import train


def cold_table(t, train=True):
    z = load(t, train)
    sel = z.columns[:5]+z.columns[z.columns.index('author_n'):]
    left = z.select(sel).filter(pl.col('age')<0)
    right = pl.read_parquet(launch_file(t, train))
    df = left.join(right, how='left', on='pid', maintain_order='left')
    return df

def cold_features(z):
    # Separate title-level signals from author-level priors
    hits = z['pr_hitpow']
    sim = z['pr_titlepow']
    h = z['pr_peak']
    x = np.log1p(sim*.65+hits*.23+.12*h)
    z['potential'] = x
    z['potentialp'] = np.exp(.85*x)
    z['headroom'] = np.maximum(0, z['authsize']-z['author_n'])
    z['more'] = z['headroom']/np.maximum(1, z['authsize'])
    z['est_year'] = 2008+z['t']/365.25
    z['year_diff'] = np.where(z['tyear']>0, z['tyear']-z['est_year'], 0.).astype('float32')
    z['new_ed'] = np.maximum(0, z['mainsize']-z['same_n'])
    for key in ['author', 'series']:
        k = key+'_latest'
        z[k] = np.where(z[key+'_n']>0, z[k], -1.)
    return z

def prior(z, traffic=None, train=True):
    return np.log(1.5+np.exp(.88*z['potential'])*.42+np.exp(z['loc64init'])*.30)

def cold_cols(z):
    return [c for c in z if c not in ['pid', 't', 'y', 'age', 'cnt']]
