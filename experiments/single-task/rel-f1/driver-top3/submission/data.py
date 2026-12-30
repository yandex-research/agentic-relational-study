"""Data layer for the frozen-preseason F1 forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path('/input/relbench/rel-f1')
TASK = 'driver-top3'
CUTOFF = 2010
WINDOW = np.timedelta64(30, 'D')


def read(name):
    return pd.read_parquet(ROOT / 'db' / (name + '.parquet'))


def drivers():
    return read('drivers').set_index('driverId')[['driverRef', 'dob']]


def records(origin):
    """One observation per start, strictly before Jan 1 of `origin`."""
    assert origin <= CUTOFF
    freeze = pd.Timestamp(origin, 1, 1)
    results = read('results')
    qualifying = read('qualifying')
    results = results.loc[(results.date < freeze) & (results.date.dt.year >= 1965)]
    qualifying = qualifying.loc[qualifying.date < freeze].rename(
        columns={'position': 'q', 'date': 'qdate'})
    x = results.merge(qualifying[['raceId', 'driverId', 'q', 'qdate']],
                      on=['raceId', 'driverId'], how='left')
    # Qualifying is patchy prior to 2003. Ignore non-starters with grid=0
    # unless we have actual qualifying (position and grid are NOT identical).
    x['q'] = x.q.fillna(x.grid.replace(0, np.nan))
    x['qdate'] = x.qdate.fillna(x.date - np.timedelta64(1, 'D'))
    x = x.dropna(subset=['q']).sort_values(['date', 'driverId']).reset_index(drop=True)
    x['year'] = x.date.dt.year
    driver = drivers()
    x['d'] = x.driverId.map(driver.driverRef)
    x['age'] = (x.date - x.driverId.map(driver.dob)).dt.days / 365.25
    x['starts'] = x.groupby('d').cumcount()
    team = x.constructorId.map(read('constructors').set_index('constructorId').constructorRef)
    # Common keys for the same operation across changes of ownership / name.
    x['team'] = team.mask((team == 'renault') & (x.year < 1990), 'renault_old').replace({
        'bmw_sauber': 'sauber', 'bar': 'brawn', 'honda': 'brawn',
        'minardi': 'toro_rosso', 'stewart': 'red_bull', 'jaguar': 'red_bull',
        'mf1': 'force_india', 'jordan': 'force_india', 'spyker_mf1': 'force_india',
        'spyker': 'force_india', 'toleman': 'renault', 'benetton': 'renault',
        'footwork': 'arrows', 'ligier': 'prost', 'leyton': 'march',
    })
    order = x.groupby('year').date.rank(method='dense')
    x['frac'] = (order - 0.5) / order.groupby(x.year).transform('max')
    x['top'] = x.q.le(3).astype(int)
    # Convert ranks to normal scores. The last few places, like the front
    # few, are relatively far apart on this scale. Larger = faster.
    field = x.groupby('raceId').q.transform('size')

    def speed(pos):
        return -ndtri(((pos - .45) / field).clip(.01, .99))

    x['qz'] = speed(x.q)
    race = speed(x.position).fillna(x.qz)
    fastest = speed(x['rank']).fillna(race)
    x['pace'] = .70 * x.qz + .18 * race + .12 * fastest
    return x


def windows(history, start_year, stop_year):
    """Auxiliary 30-day labels from completed seasons, end-exclusive year bound."""
    assert start_year < stop_year <= CUTOFF
    start = pd.Timestamp(start_year, 1, 1)
    end = pd.Timestamp(stop_year, 1, 1)
    active = history.loc[history.qdate.gt(start) & history.qdate.le(end)].copy()
    # As in the task, include the right endpoint, exclude the left one.
    slot = (active.qdate - start - np.timedelta64(1, 'ns')) // WINDOW
    active['date'] = start + slot * WINDOW
    active = active[active.date + WINDOW <= end]
    return active.groupby(['date', 'driverId'], as_index=False).agg(qualifying=('top', 'max'))


def official_val():
    x = pd.read_parquet(ROOT / 'tasks' / TASK / 'val.parquet')
    assert x.date.min() >= pd.Timestamp(2005, 1, 1)
    assert x.date.max() + WINDOW <= pd.Timestamp(CUTOFF, 1, 1)
    return x
