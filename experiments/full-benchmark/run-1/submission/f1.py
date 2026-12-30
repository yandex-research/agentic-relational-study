"""Pre-season prior model. The history is frozen, even for long-horizon queries.

The manual features are paddock priors at the respective New Year, not a calendar
or any subsequent race data. We don't know the future field. We give more weight
to the initial car short term and to the driver in longer-term forecasts.
"""
from common import *
from scipy.special import expit
B = Bench('f1')

# Expected competitiveness by constructor, including winter transfer expectations
# around January 1. Units: approximate running order in clean air, before
# retirement risk, not expected result. The driver column indicates scouting
# tier A+-E (champion contender -> backmarker), not an ordering within a team.
# For 2005: Ferrari dominated, two very strong McLaren drivers, Renault & BAR
# next. For 2010: Red Bull & McLaren's late 2009 pace, the Ferrari works car,
# Mercedes' Brawn acquisition, and three or more brand-new teams at the back.
PRESEASON = {
    2005: [('Ferrari', 2.5, 'michael_schumacher:A+ barrichello:B'),
          ('McLaren', 4.5, 'raikkonen:A+ montoya:A'),
          ('Renault', 5.5, 'alonso:A+ fisichella:B'),
          ('BAR', 6.5, 'button:A sato:C'),
          ('Williams', 9, 'webber:B heidfeld:B pizzonia:C'),
          ('Toyota', 11, 'ralf_schumacher:B trulli:B'),
          ('Sauber', 12, 'massa:B villeneuve:C'),
          ('Red Bull', 14, 'coulthard:B klien:C liuzzi:C'),
          ('Jordan', 17, ''), ('Minardi', 19, '')],
    2010: [('Red Bull', 2.5, 'vettel:A+ webber:A'),
          ('McLaren', 4, 'hamilton:A+ button:A'),
          ('Ferrari', 4.5, 'alonso:A+ massa:A'),
          ('Mercedes', 6.5, 'rosberg:A michael_schumacher:A'),
          ('Renault', 10, 'kubica:A'),
          ('Williams', 11, 'barrichello:B hulkenberg:B'),
          ('Sauber', 12, 'kobayashi:B'),
          ('Force India', 13, 'sutil:C liuzzi:C'),
          ('Toro Rosso', 15, 'buemi:C alguersuari:C'),
          ('Lotus', 20, 'trulli:B kovalainen:C'),
          ('Virgin', 21, 'glock:B grassi:C'),
          ('Campos', 22, 'bruno_senna:C'), ('US F1', 23, '')]
}
# Prior for junior drivers without a car assignment, e.g. manufacturer proteges
# and F3 / GP2 prospects known at the time. This only influences the estimate
# for a driver if asked; no entry or debut is forecast.
TALENT = {
    2005: 'hamilton:A rosberg:B kovalainen:B vettel:B piquet_jr:B glock:C kubica:B davidson:C',
    2010: 'raikkonen:A heidfeld:B grosjean:B resta:B ricciardo:B perez:C maldonado:C petrov:C bianchi:B bottas:B hartley:B nakajima:C bourdais:C piquet_jr:C sato:C'
}
SKILL = {'A+': 2., 'A': 1.25, 'B': .45, 'C': -.4, 'D': -1.}


def drivers():
    yr = B.cut.year
    prior = {}
    talent = {}
    for team, pace, roster in PRESEASON[yr] + [(None, None, TALENT[yr])]:
        for pair in roster.split():
            name, tier = pair.split(':')
            name = name.lower()
            if pace:
                prior[name] = pace
            talent[name] = SKILL[tier]
    d = B.read('drivers').set_index('driverId')
    r = B.read('results', timecol='date')
    r = r[(r.date >= B.cut - pd.DateOffset(years=6)) & (r.grid > 0)].copy()
    r['years'] = yr - r.date.dt.year - 1
    r['grid'] = r.grid.clip(1, 24)
    r['qual'] = (r.grid <= 3) * 1.
    r['podium'] = (r.positionOrder <= 3) * 1.
    r['speedrank'] = .55 * r.grid + .45 * r.positionOrder
    r['dist'] = (r.statusId == 1) * 1.
    r['out'] = r.position.isna() * 1.
    r['vs'] = r.speedrank - r.groupby(['raceId', 'constructorId']).speedrank.transform('mean')
    r['vsp'] = r.grid - r.groupby(['raceId', 'constructorId']).grid.transform('mean')
    r['w'] = .61**r.years
    a = r.groupby('driverId')

    def history(c, base, shrink=3):
        return (((r[c] * r.w).groupby(r.driverId).sum() + shrink * base) / (a.w.sum() + shrink)).reindex(d.index,
            fill_value=base)
    d['age'] = yr - d.dob.dt.year
    d['form'] = history('speedrank', 13)
    d['qual'] = history('qual', .03)
    d['podium'] = history('podium', .05)
    d['out'] = history('out', .22, 10)
    d['dist'] = history('dist', .35, 7)
    d['opp'] = history('vs', 0, 10)
    d['qopp'] = history('vsp', 0, 10)
    d['exp'] = a.size().reindex(d.index, fill_value=0)
    d['s'] = d.driverRef.map(talent).fillna(((12 - d.form) / 5 - d.opp * .25 - .75).clip(-1.3, 1.))
    d['car'] = d.driverRef.map(prior)
    d['peak'] = r.groupby(['driverId', 'years']).points.mean().groupby(level=0).max().reindex(d.index, fill_value=0)
    return d


def project(table, task, q):
    d = table.reindex(q.driverId).reset_index(drop=True)
    lead = (q.date.reset_index(drop=True) - B.cut).dt.days / 365.25
    large = (B.cut.year >= 2010)
    field = 21 + 3 * large
    age = d.age + lead
    # Combine preseason strength with multi-season pace projections.
    skill = d.s - .065 * (age - 32).clip(lower=0)
    champion = d.peak.clip(0, 5) / 5
    prospect = (d.age < 26) & (d.s > 0)
    upside = (prospect * 1. + (d.age < 23) * .3) * np.minimum(.5 * lead, 1.)
    newcomer = d.exp < 4
    base = (field / 2 + 3.4 - 5 * skill - 2.0 * champion - upside * 1.65 + .55 * d.opp + .8 * newcomer).clip(2.4,
        field - 2)
    # In the absence of history the scouting prior is uncertain. Shrink
    # the projected pace, especially over longer horizons.
    raw = field * .81 - 2.9 * skill - 1.6 * champion - upside * 2.35
    cold = (field * .705 + .25 * (age - 24)).clip(11, field * .8)
    neutral = np.where(d.exp <= 4, cold, field * .62)
    if task == 'driver-position':
        raw = .76 * raw + .24 * neutral
        base = np.where(d.car.isna(), .82 * base + .18 * neutral, base)
    pace = d.car.fillna(raw.clip(5, field - 1))
    short = (pace + .75 * (1. - skill) + .47 * d.opp).clip(1.5, field)
    mix = 1 / (1 + (lead / 3.2)**1.5)
    proj = short * mix + base * (1 - mix)
    # Allow for change of cars over time, mainly for the very best cohort.
    rank = (proj - .35 * upside - .15 * champion).clip(1.5, field)
    rank = rank - .4 * d.s * (age < 29)
    rank = rank + 1.05 * (age > 33) * (lead / (lead + .7))
    historical = d.form
    if task == 'driver-position':
        # Forecast the median 60-day average. Incidents hurt the leaders and
        # attrition ahead helps a backmarker gain places.
        mid = (field + 1) / 2 - .6 * (lead / (lead + 1))
        forecast = rank * .83 + 2 + .9 * (d.out - .23) + .2 * newcomer
        retain = np.where(d.car.notna(), .9, .61) - .19 * (lead / (lead + 1))
        retain += .18 * (skill >= 1.55) + .13 * (d.car > field * .77)
        car_pred = mid + (forecast - mid) * retain
        return car_pred, historical
    # In a 30-day window opportunities vary slightly around the summer break
    # and winter. Use a smooth seasonal prior rather than a racing calendar.
    midpoint = q.date.reset_index(drop=True) + pd.Timedelta(15, "D")
    m = midpoint.dt.month
    prior = 2.15 - .42 * (m == 8) - .52 * (m == 3) - .6 * (m >= 11) - .75 * (m < 3)
    # Estimate seasonality from a nine-year density of historical race
    # dates. Expected exposure, not a reconstruction of any race days.
    dates = B.read('races', ['date'], timecol='date').date
    dates = dates[dates.dt.year >= B.cut.year - 9]
    shift = midpoint.dt.dayofyear.to_numpy()[:, None] - dates.dt.dayofyear.to_numpy()[None, :]
    bandwidth = 24.0
    intensity = 30 * np.exp(-.5 * (shift / bandwidth)**2).sum(1) / (9 * bandwidth * np.sqrt(2 * np.pi))
    races = .8 * intensity.clip(1.05, 2.4) + .2 * prior
    if task == 'driver-top3':
        races = .55 * races + .45 * prior + np.where(q.date.dt.dayofweek.isin([4, 5]), .16, -.065)
        quali_rank = rank + .43 * d.qopp + .5 * d.opp - 1.1 * (d.qual - .2)
        top = expit((3.45 - quali_rank) / 2.05)
        return 1 - (1 - top)**races, 1 - (1 - d.qual)**2
    # 'DNF' here includes getting lapped, so the pace component is important.
    finish = expit((10 - rank) / 3.2) * (.86 - .35 * (d.out - .2))
    return 1 - finish**races, 1 - d.dist**2


def main():
    d = drivers()
    for task in ['driver-position', 'driver-top3', 'driver-dnf']:
        q = B.query(task)
        cl = task != 'driver-position'
        p, h = project(d, task, q)
        if VALID:
            log(task, 'projection vs weighted history',
                [(w, round(score(w * p + (1 - w) * h, B.val(task), cl), 5)) for w in [0, .5, .75, .9, 1.]])
        B.put(task, p, cl)


if __name__ == '__main__':
    main()
