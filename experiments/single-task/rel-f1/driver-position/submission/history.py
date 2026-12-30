"""Frozen race history, latent pace and paired driver ratings."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from scouting import AS_OF, SUPPORT

ROOT = Path('/input/relbench/rel-f1')


def load(name):
    return pd.read_parquet(ROOT / 'db' / (name + '.parquet'))


def results_before(origin):
    r = load('results')
    r = r.loc[r.date < pd.Timestamp(origin, 1, 1)].copy()
    r = r.merge(load('drivers')[['driverId', 'dob']], on='driverId', validate='m:1')
    r.sort_values(['date', 'positionOrder'], inplace=True, ignore_index=True)
    r['year'] = r.date.dt.year
    r['phase'] = r.groupby('year').date.rank(method='dense', pct=True)
    r['age'] = (r.date - r.dob).dt.days / 365.25
    race = r.groupby('raceId')
    r['size'] = race.positionOrder.transform('size')
    r['dnf'] = r.position.isna().astype(float)

    # Percentiles with midpoints, smaller is better. Treat grid 0 as
    # pit lane or non-qualification. Don't confuse 'position' (frequently
    # missing) with the unrestricted 'positionOrder' used by the task.
    starters = (r.grid > 0).groupby(r.raceId).transform('sum')
    grid = r.grid.where(r.grid > 0, np.where(r.laps == 0, 100 + r.positionOrder, starters + 1))
    r['qual'] = (grid.groupby(r.raceId).rank() - .5) / r['size']
    classified = race.position.transform('count').clip(lower=1)
    r['finish'] = ((r.position - .5) / classified).clip(.01, .99)
    # Separate pace and retirement risk. Use just the grid for non-finishers.
    pace = .54 * r.qual + .46 * r.finish.fillna(r.qual)
    r['z'] = -ndtri(pace.clip(.01, .99))
    return r


def paired_ratings(r, origin):
    """Estimate individual pace from same-weekend, same-car comparisons.

    Regress differences on indicators e_i - e_j, hence the graph Laplacian
    in the normal equations. Shrink the estimates (few teammates/driver).
    """
    cols = ['raceId', 'constructorId', 'driverId', 'age', 'year', 'qual', 'finish', 'z']
    a = r.loc[r.year >= origin - 18, cols].copy()
    a['starts'] = a.groupby('driverId').cumcount()
    a['i'], drivers = pd.factorize(a.driverId)
    m = a.merge(a, on=['raceId', 'constructorId', 'year'], suffixes=('', '_other'))
    m = m.loc[m.driverId != m.driverId_other]
    q = m.qual_other - m.qual
    f = (m.finish_other - m.finish).fillna(q)
    duel = .6 * np.sign(q) + .4 * np.sign(f)
    delta = .58 * (.58*q + .42*f) + .15 * (m.z - m.z_other)/4 + .27 * duel/5

    def penalty(age, starts):
        return .09 * np.exp(-starts / 14) + .012 * np.maximum(age - 34, 0)

    delta += penalty(m.age, m.starts) - penalty(m.age_other, m.starts_other)
    w = np.exp2(-(origin - 1 - m.year.to_numpy()) / 5.)
    # Both orientations of each comparison are in m
    n = len(drivers)
    lap = np.zeros((n, n))
    np.add.at(lap, (m.i, m.i_other), -w)
    np.fill_diagonal(lap, -lap.sum(axis=1) + 10.)
    rhs = np.bincount(m.i, delta * w, minlength=n)
    return pd.Series(np.linalg.solve(lap, rhs), index=drivers, name='rating')


def snapshot(r, origin):
    """One fixed set of features per driver. Does not need queries."""
    d = load('drivers').set_index('driverId')[['driverRef', 'dob']]
    d['age'] = (pd.Timestamp(origin, 1, 1) - d.dob).dt.days / 365.25
    d['rating'] = paired_ratings(r, origin)
    g = r.groupby('driverId')
    d['n'] = g.size()
    d['debut'] = g.age.first()
    d['gap'] = origin - 1 - g.year.max()
    d['last_team'] = g.constructorId.last()
    last = r.loc[r.year == g.year.transform('max')].groupby('driverId')
    d['last_z'] = last.z.mean()
    d['last_n'] = last.size()
    d = d.fillna({'n': 0, 'last_n': 0, 'gap': 0., 'debut': 23.5, 'rating': 0.})

    # As-of information augments (does not update) the historical features.
    ratings, seats, ready, connections = AS_OF[origin]
    name = d.driverRef
    d['merit'] = name.map(ratings)
    d['budget'] = name.map({n: b for c, b, names in seats for n in names.split()})
    d['link'] = name.map(connections)
    d['ready'] = name.isin(ready.split())
    d['backing'] = name.map(SUPPORT[origin]).fillna(0.)
    d['team'] = name.map({n: c for c, b, names in seats for n in names.split()})
    d['startup'] = d.team.eq('startup')

    c = load('constructors').set_index('constructorId')[['constructorRef']]
    last = r.loc[r.year == r.groupby('constructorId').year.transform('max')]
    c['last'] = last.groupby('constructorId').z.mean()
    c['late'] = last.loc[last.phase > .55].groupby('constructorId').z.mean()
    c['tri'] = r[r.year >= origin - 3].groupby('constructorId').z.mean()
    c['form'] = .37*c['last'] + .28*c.late + .35*c.tri
    d['car_form'] = d.team.map(c.set_index('constructorRef').form)
    d['same_team'] = d.team.eq(d.last_team.map(c.constructorRef)).fillna(False)
    d['relative'] = (d.last_z - d.last_team.map(c['last'])).fillna(0.).clip(-.45, .45)
    d['relative'] *= d.last_n.clip(0, 16) / 16.
    return {row.Index: row for row in d.itertuples()}
