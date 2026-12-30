"""A regularized driver + car model and multi-season preseason forecast."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit

from data import drivers, records, windows
from paddock import OUTLOOK


@dataclass(frozen=True)
class Config:
    # Strength of scouting prior in the driver regression (in race units).
    driver_penalty: float = 75.
    car_form_weight: float = .15
    driver_weight: float = 1.
    affiliation_weight: float = .95
    seat_reversion: float = .075
    development: float = .45
    uncertainty: float = .18
    exposure_weight: float = .10
    switch_cost: float = .10


def age_cost(age):
    return .035 * np.maximum(age - 32, 0) + .022 * np.maximum(age - 37, 0)


def driver_car_ratings(history, origin, prior, penalty):
    """Robust ridge regression with one effect per driver and team-season.

    Compare drivers *in the same car*; infer a common scale across teams
    from transfers. The dependent variable is chassis + driver at prime,
    i.e. we undo the expected rookie/veteran handicap first.
    """
    h = history.loc[history.year >= origin - 12].copy()
    handicap = (age_cost(h.age) + .33 * np.exp(-h.starts / 20.)
                + .04 * np.maximum(22 - h.age, 0))
    y = (h.pace + handicap).to_numpy()
    recency = np.exp(.2 * (h.year + h.frac - origin)).to_numpy()
    drv = pd.get_dummies(h.d, dtype=float)
    car = pd.get_dummies(h.team + ':' + h.year.astype(str), dtype=float)
    design = np.column_stack((drv, car))
    # Mild shrinkage to the field average for the car. Much stronger
    # shrinkage for the driver: in many seasons there's only one team-mate.
    p = drv.shape[1]
    mean = np.r_[prior.reindex(drv.columns).fillna(-.05), np.zeros(car.shape[1])]
    reg = np.r_[np.full(p, penalty), np.full(car.shape[1], .55)]
    weights = recency
    for _ in range(3):
        xtw = design.T * weights
        coef = solve(xtw @ design + np.diag(reg), xtw @ y + reg * mean,
                     assume_a='pos')
        # Downweight outliers (crashes, penalties in the grid proxy, etc.).
        error = np.abs(design @ coef - y)
        weights = recency * np.clip(.7 / np.maximum(.01, error), .2, 1.)
    skill = pd.Series(coef[:p], index=drv.columns)

    # Estimate recent car form independently of the projected line-up.
    # The better car in each team is informative when one fails to set a lap.
    h['residual'] = h.pace - (h.d.map(skill) - handicap)
    recent = h[h.year >= origin - 4]
    races = (recent.groupby(['team', 'year', 'frac', 'raceId']).residual
             .agg(['mean', 'max']).reset_index())
    races['form'] = .6 * races['mean'] + .4 * (races['max'] - .25)
    w = np.exp(1.85 * (races.year + races.frac - origin))
    form = (races.form * w).groupby(races.team).sum() / w.groupby(races.team).sum()
    median = races[races.year == origin - 1].groupby('team').form.median()
    return skill, .65 * form + .35 * median


def opportunity_table(history, origin):
    """Expected qualifying opportunities by day of year and 4/5-Saturday window.

    Only historical race dates; smooth over calendar shifts from year to
    year. Estimate on windows with racing, regularizing very sparse days.
    """
    races = history[history.year >= origin - 8].drop_duplicates('raceId')
    year = races.year.to_numpy()
    years = np.unique(year)
    day = races.qdate.dt.dayofyear.to_numpy()
    diff = day - np.arange(367)[:, None]
    weight = np.exp(-1.35 * (origin - years) / 8.)
    values = []
    for weekends in (4, 5):
        # Anchor to the first Saturday; the +/- 3 day bands define weeks.
        inside = (diff >= -3) & (diff < weekends * 7 - 3)
        counts = inside.astype(float) @ (year[:, None] == years)
        numer = gaussian_filter1d(counts @ weight, 9.)
        denom = gaussian_filter1d((counts > 0) @ weight, 9.)
        values.append((numer + .05) / (denom + .05))
    return np.array(values)


def driver_profiles(history, origin, config):
    """Build features for the entire static driver table before reading queries."""
    info = OUTLOOK[origin]
    scouting = .245 * (pd.Series(info.grades()) - 2.9)
    skill, form = driver_car_ratings(history, origin, scouting, config.driver_penalty)
    drivers_db = drivers()
    full_index = drivers_db.driverRef
    stats = pd.DataFrame(index=full_index)
    stats['age'] = ((pd.Timestamp(origin, 7, 1) - drivers_db.dob).dt.days / 365.25).to_numpy()
    past = history.groupby('d')
    stats['n'] = past.size().reindex(full_index, fill_value=0)
    stats['skill'] = skill.reindex(full_index).fillna(scouting).fillna(-.155)
    gap = (origin - 1 - past.year.max()).reindex(full_index, fill_value=0)
    # A broken-off campaign (e.g. injury) or a multi-year absence adds
    # adaptation risk beyond ordinary ageing.
    partial = (past.frac.last().reindex(full_index).lt(.7) & (gap == 0) & (stats.n > 40))
    stats['layoff'] = .18 * partial + .13 * np.minimum(gap / 2., 1.)

    last = past.team.last().reindex(full_index)
    override = pd.Series(info.moves).reindex(full_index)
    team = override.fillna(last.mask(gap > 0))
    stats['unattached'] = team.isna() | team.eq('open')
    stats['changed'] = (~stats.unattached) & team.ne(last)
    # Convert technical grades to the same approximate field-SD scale.
    current = {k: .4 * (v[0] - 2.5) for k, v in info.projects.items()}
    potential = {k: .4 * (v[1] - 2.5) for k, v in info.projects.items()}
    stats['design'] = team.map(current).fillna(-.65)
    stats['potential'] = team.map(potential).fillna(-.55)
    stats['form'] = team.map(form).fillna(stats.design)
    stats['affiliate'] = pd.Series(info.links, dtype=object).map(potential)
    stats.index = drivers_db.index
    return stats


class Forecast:
    def __init__(self, origin, config=Config()):
        self.origin = origin
        self.config = config
        history = records(origin)
        self.profiles = driver_profiles(history, origin, config)
        self.exposure = opportunity_table(history, origin)

    def score(self, queries):
        """One independent forecast per (driverId, date). No set-level features."""
        cfg = self.config
        f = self.profiles.loc[queries.driverId.to_numpy()].reset_index(drop=True)
        date = pd.to_datetime(queries.date).dt
        horizon = date.year.to_numpy(dtype=float) - self.origin
        day = date.dayofyear.to_numpy()
        phase = np.clip((day - 179.) / 249., -.5, .5)
        # Forecast the amount of practice by the middle of the window.
        practice = f.n + 8. + 13. * horizon
        driver = (f.skill - age_cost(f.age + horizon) - .35 * np.exp(-practice / 20.)
                  - f.layoff)
        adaptation = (cfg.switch_cost * f.changed * np.exp(-.5 * horizon)
                      - .09 * phase * (f.changed.astype(float) + np.exp(-f.n / 20.))
                      * np.exp(-.6 * horizon))

        # First use the near-term technical assessment and measured team pace;
        # then gradually put more weight on sustained engineering resources.
        start = f.design + cfg.car_form_weight * (f.form - f.design)
        progress = 1. - np.exp(-(cfg.development * horizon) ** 1.5)
        car = start + progress * (f.potential - start)
        car += .10 * phase * (f.potential - f.design)
        car = car.mask(f.unattached, np.clip(1.25 * driver - .36, -.6, .45))
        # Junior links are most important if a driver has no known seat;
        # otherwise, promotion takes time. Also allow some seat turnover.
        mobility = np.where(f.unattached, .94, 1. - np.exp(-2. * horizon))
        car += cfg.affiliation_weight * mobility * (f.affiliate.fillna(car) - car)
        market = np.clip(1.55 * driver - .28, -.8, .85)
        car += cfg.seat_reversion * (1. - np.exp(-.65 * horizon)) * (market - car)

        first_sat = (5 - date.dayofweek.to_numpy()) % 7
        count = self.exposure[(first_sat <= 1).astype(int), (day + first_sat - 1) % 366 + 1]
        signal = (car + cfg.driver_weight * driver - adaptation
                  + cfg.exposure_weight * (count - 2.)).to_numpy(dtype=float)
        # More uncertainty in multi-year forecasts: reduce the slope of
        # the log-odds about a common reference level.
        return .78 + (signal - .78) * np.exp(-cfg.uncertainty * horizon)


def calibrate(origin, config=Config()):
    """Fit a monotone logistic link using only completed earlier backtests."""
    history = records(origin)
    samples = []
    # Do not count the same race twice, even when validation folds overlap.
    for start, end in [(1998, 2001), (2002, 2005), (2005, 2007), (2007, 2010)]:
        if start >= origin:
            continue
        y = windows(history, start, min(end, origin))
        pred = Forecast(start, config).score(y[['date', 'driverId']])
        samples.append(np.column_stack([pred, y.qualifying]))
    if not samples:
        return -3.4, 3.2
    rating, target = np.concatenate(samples).T

    def loss(b):
        z = b[0] + rating * b[1]
        err = expit(z) - target
        return np.sum(np.logaddexp(0., z) - target * z), np.array([err.sum(), err @ rating])

    result = minimize(loss, [-3.4, 3.2], jac=True, method='L-BFGS-B',
                      bounds=[(-10., 0.), (.1, 10.)])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
