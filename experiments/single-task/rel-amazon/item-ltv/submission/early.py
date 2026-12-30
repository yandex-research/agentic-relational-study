"""Specialist for the transition from advance copies to wide release."""
import numpy as np
import polars as pl
from table import load
from warm import warm_features
from chrono import chrono_columns
from seasons import season_file
from behavior import behavior_file
from releases import launch_file
from cold import cold_features, prior
from rates import baseline
from net import train


def early_table(t, train=True):
    z = pl.concat([load(t, train), pl.read_parquet(season_file(t, train)), pl.read_parquet(behavior_file(t, train))], how='horizontal')
    z = z.filter(pl.col('age') <= 365)
    return z.join(pl.read_parquet(launch_file(t, train)), on='pid', how='left', maintain_order='left')

def early_features(z, tr):
    z = cold_features(warm_features(z, tr))
    pot = np.expm1(z['potential'])
    z['potentialfrac'] = (pot+2)/(z['cnt']+2)
    z['first_v_lag'] = np.where(z['firstv'] >= 0, z['age']-z['firstv'], z['age']+1.)
    z['vfirst_pct'] = z['first_v_lag']/(z['age']+2)
    z['vfrac2'] = (z['v91']+.3)/(z['c91']+1)
    z['direct'] = (1-z['tx_advance4096'])*(z['vr4096']+.1)
    z['direct_count'] = z['direct']*z['cnt']
    z['release_ind'] = np.maximum(np.maximum(z['tx_advance4096'], z['arc4096']), z['free4096'])
    z['v_age'] = np.maximum(0, (z['age']-z['qt25']))
    z['fulllag'] = np.maximum(0, z['age']-np.maximum(z['firstv'], z['firstweek5']))
    z['only_free'] = np.where(z['firstv']<0, z['release_ind'], 0.)
    z['recent_v_age'] = np.maximum(0, z['qt25']-z['firstv'])
    z['known'] = 1.*(z['age'] >= 0)
    return z

def early_baseline(z, tr, train=True):
    b = baseline(z, tr, train)
    launch = prior(z)
    # Books with few verified reviews and books with pre-release readers
    # are often just entering the market.
    mix = np.exp(-np.maximum(0, z['firstv']+1)/9)*np.exp(-z['cnt']/40)
    mix = np.where(z['age'] >= 0, mix*.65, 1.)
    return b+mix*(launch-b)

def early_cols(z, mode=0):
    if mode == 1:
        return chrono_columns(z, wide=True)
    base = chrono_columns(z, wide=False)
    pos = list(z).index('author_n')
    cols = base+[c for c in list(z)[pos:] if c.startswith(('author_', 'series_', 'pr_', 'sim_', 'sm_', 'imp', 'im_', 'rec95', 'tx_', 'gr_'))]+list(z)[list(z).index('potential'):]
    return list(dict.fromkeys(cols))
