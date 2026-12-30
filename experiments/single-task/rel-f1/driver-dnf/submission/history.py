"""Frozen race history, form, and comparison of drivers via teammates."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path('/input/relbench/rel-f1')


def table(name):
    return pd.read_parquet(DATA / 'db' / (name + '.parquet'))


# Carry form over name/ownership changes at the same operation. These
# are equivalence classes, not predictions of later constructor names.
ALIASES = {
    'footwork': 'arrows', 'leyton': 'march', 'prost': 'ligier',
    'toleman': 'benetton', 'renault': 'benetton',
    'stewart': 'red_bull', 'jaguar': 'red_bull',
    'bmw_sauber': 'sauber', 'mf1': 'jordan', 'spyker_mf1': 'jordan',
    'spyker': 'jordan', 'force_india': 'jordan', 'toro_rosso': 'minardi',
    'honda': 'bar', 'brawn': 'bar',
}


def get_entries(end):
    """One observation per historical race entry. end is an exclusive year."""
    r = table('results')
    r = r[(r.date < pd.Timestamp(end, 1, 1)) & (r.date >= '1975')].copy()
    r = r.merge(table('races')[['raceId', 'circuitId', 'year', 'round']])
    r = r.merge(table('circuits')[['circuitId', 'circuitRef']])
    r = r.merge(table('drivers')[['driverId', 'driverRef', 'dob']])
    r = r.merge(table('constructors')[['constructorId', 'constructorRef']])
    r = r.sort_values(['date', 'driverRef']).reset_index(drop=True)
    r['driver'] = r.driverRef
    r['team'] = r.constructorRef.replace(ALIASES)
    r.loc[(r.year < 1986) & (r.constructorRef == 'renault'), 'team'] = 'renault_old'
    r['age'] = (r.date - r.dob).dt.days / 365.25
    r['experience'] = r.groupby('driver').cumcount()

    r['full'] = (r.statusId == 1).astype(float)
    r['classified'] = r.position.notna().astype(float)
    r['crash'] = r.statusId.isin([3, 4, 20]).astype(float)
    race = r.groupby('raceId')
    n = race.full.transform('size').clip(upper=26)
    grid = (1 - (r.grid.replace(0, 100) - .5) / n).clip(lower=0)
    place = 1 - (r.position - .5) / race.classified.transform('sum')
    fast = 1 - (r['rank'].replace(0, np.nan) - .5) / n
    # Pace estimate for the race. Use starting position even in the event of
    # a retirement. Fastest lap rank is useful but only recorded recently.
    r['speed'] = (grid + 1.25*place.fillna(0) + .55*fast.fillna(0)) / (
        1 + 1.25*place.notna() + .55*fast.notna())
    r['vs_acc'] = race.crash.transform('mean') - r.crash
    r['vs_class'] = r.classified - race.classified.transform('mean')
    r['vs_full'] = r.full - race.full.transform('mean')
    r['place'] = place
    team = r.groupby(['raceId', 'team'])
    for key in ['speed', 'place']:
        r['diff_' + key] = 2*(r[key] - team[key].transform('mean')).fillna(0)
    return r


def form(h, group, cols, weight):
    num = h[cols].mul(weight, axis=0).groupby(h[group]).sum()
    den = pd.Series(weight, index=h.index).groupby(h[group]).sum()
    return num.div(den, axis=0)


def age_penalty(age, starts):
    """Weak shape prior in pace percentile units."""
    return (.09*np.exp(-starts/16) + .0013*np.maximum(age-32, 0)**2).clip(0, .18)


def driver_ratings(hist, year):
    """Solve for pace_i - pace_j given performance differences in like cars.

    Ridge regularization puts disconnected parts of the graph on a
    common scale. Downweight older results with a four-year half-life.
    """
    h = hist[hist.year >= year-14]
    i, drivers = pd.factorize(h.driver)
    keys = [h.raceId, h.team]
    speed = h.speed + age_penalty(h.age, h.experience)
    w = np.exp2(-(year-1-h.year)/4).values
    # Normal equations for the weighted teammate comparisons.
    pair = pd.Series(i, index=h.index).groupby(keys)
    good = pair.transform('size').values == 2
    j = np.where(good, pair.transform('sum').values - i, i)
    diff = 2*(speed - speed.groupby(keys).transform('mean')).values
    mat = np.eye(len(drivers))*5
    np.add.at(mat, (i, i), w)
    np.add.at(mat, (i, j), -w)
    rhs = np.bincount(i, w*diff*good)
    return pd.Series(np.linalg.solve(mat, rhs), index=drivers)


def winter(entries, year):
    """No current season races available, even for long-lead forecasts."""
    h = entries[entries.year < year]
    prev = h[h.year == year-1]
    late = prev[prev['round'] > prev['round'].max()//2]
    latest = h.drop_duplicates('driver', keep='last').set_index('driver')
    d = pd.DataFrame(index=latest.index)
    d['last'] = latest.team
    d['gap'] = year - 1 - latest.year
    d['n'] = latest.experience + 1
    d['rating'] = driver_ratings(h, year)
    fields = ['speed', 'vs_acc', 'vs_class', 'vs_full', 'diff_speed', 'diff_place']
    d = d.join(form(h, 'driver', fields, np.exp2(-(year-1-h.year)/3)).add_prefix('long_'))
    d['mid_speed'] = form(h, 'driver', ['speed'], np.exp2(-(year-1-h.year)/.85)).speed
    d['mid_full'] = form(h, 'driver', ['full'], np.exp2(-(year-1-h.year)/.85)).full
    d['last_speed'] = prev.groupby('driver').speed.mean()
    d['late_speed'] = late.groupby('driver').speed.mean()

    # Career milestones. These are all computed from past results, including
    # a proxy for championship position using each year's sum of points.
    d['debut'] = h.groupby('driver').age.min()
    d['first_win'] = h[h.position == 1].groupby('driver').age.min()
    d['first_pod'] = h[h.position <= 3].groupby('driver').age.min()
    pts = h.groupby(['year', 'driver']).points.sum()
    pos = pts.groupby(level=0).rank(method='min', ascending=False)
    d['best_rank'] = pos.groupby(level=1).min()
    d['badge'] = (.5*(d.best_rank <= 2) + .2*(d.best_rank <= 4) + .3*(d.first_win < 25.5)
                  + .2*(d.first_pod < 24) + .2*(d.debut <= 21.5)).clip(0, 1.3)

    t = prev.groupby('team').speed.mean().to_frame('team_speed')
    t['tlate_speed'] = late.groupby('team').speed.mean()
    t['tlong_speed'] = form(h, 'team', ['speed'], np.exp2(-(year-1-h.year)/1.8)).speed
    t['team_driver'] = prev.driver.map(d.rating).groupby(prev.team).mean()
    return d, t
