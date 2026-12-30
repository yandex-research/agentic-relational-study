"""Forecast how much racing, and how much lapping, to expect in 30 days."""
from datetime import datetime
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit

# Winter planning prior for the first season only. Dates in the FIA calendar
# published *before* the cutoff (December World Motor Sport Council).
# These are planned GP weekends, not times of task queries or actual results.
# For later seasons we have no such knowledge; model uncertainty with a mix of
# templates, including a jittered version of the preseason plan.
PLANS = {
    2005: '''0306 albert_park 0320 sepang 0403 bahrain 0424 imola 0508 catalunya
          0522 monaco 0529 nurburgring 0612 villeneuve 0619 indianapolis
          0703 magny_cours 0710 silverstone 0724 hockenheimring 0731 hungaroring
          0821 istanbul 0904 monza 0911 spa 0925 interlagos 1009 suzuka 1016 shanghai''',
    2010: '''0314 bahrain 0328 albert_park 0404 sepang 0418 shanghai 0509 catalunya
          0516 monaco 0530 istanbul 0613 villeneuve 0627 valencia 0711 silverstone
          0725 hockenheimring 0801 hungaroring 0829 spa 0912 monza 0926 marina_bay
          1010 suzuka 1024 yeongam 1107 interlagos 1114 yas_marina''',
}


def circuit_strength(entries, origin):
    """Estimate event effects in probability units. Short circuits tend to
    lap more of the field. Pool across seasons after removing year effects."""
    r = entries[(entries.year < origin) & (entries.year >= origin-14)]
    ev = r.groupby('raceId').agg(year=('year', 'first'), date=('date', 'first'),
                                 circuit=('circuitRef', 'first'), laps=('laps', 'max'),
                                 p=('full', 'mean'))
    ev['res'] = ev.p - ev.groupby('year').p.transform('mean')
    med = ev.groupby('circuit').laps.median()
    ev['lap'] = ev.circuit.map(med)
    t = ((ev.date.dt.dayofyear-185)/120).clip(-1, 1)
    x = np.column_stack([t, (62-ev.lap)/15])
    coef = np.linalg.solve(x.T@x + np.diag([40, 25]), x.T@ev.res)
    residual = ev.res - x@coef
    g = residual.groupby(ev.circuit)
    effect = (g.sum()/(g.size()+9) + (62-med)*coef[1]/15).to_dict()
    return effect, coef[0]


def plan(origin):
    tokens = PLANS[origin].split()
    return [(datetime(origin, int(day[:2]), int(day[2:])), name)
            for day, name in zip(tokens[::2], tokens[1::2])]


class Calendar:
    def __init__(self, entries, origin, with_plan=True):
        self.origin = origin
        self.templates = {}
        r = entries[(entries.year < origin) & (entries.year >= origin-6)]
        r = r.drop_duplicates('raceId')
        for y, g in r.groupby('year'):
            self.templates[y] = list(zip(g.date.dt.normalize(), g.circuitRef))
        if with_plan and origin in PLANS:
            self.templates[origin] = plan(origin)
        self.effect, self.trend = circuit_strength(entries, origin)

    @lru_cache(maxsize=10)
    def scenarios(self, year):
        rows = []
        for y, template in self.templates.items():
            # Align weekdays and allow a few weeks of movement. This way
            # windows containing five Sundays can have higher exposure.
            if year == y:
                shifts = [(0, 1.)]
                wt = 25.  # first year announced plan gets ~90% weight
            else:
                shifts = [(-14, .075), (-7, .24), (0, .37), (7, .24), (14, .075)]
                wt = 2.4 if y == self.origin else .65**(self.origin-y-1)
            dt = (datetime(year, 1, 1) - datetime(y, 1, 1)).days
            ds = np.array([d.timetuple().tm_yday for d, _ in template])
            strength = np.array([self.effect.get(s, 0.) for _, s in template])
            for shift, w in shifts:
                dd = ds + (7*round(dt/7)-dt) + shift
                effects = strength + self.trend*np.clip((dd-185)/120, -1, 1)
                rows.append((wt*w, dd, effects))
        return rows

    @lru_cache(maxsize=512)
    def features(self, date):
        # For a midnight forecast the upcoming Sunday race is in the interval
        # if its date is [date, date+29], as GPs occur later in the day.
        t = date.timetuple().tm_yday
        weights = np.zeros(4)
        effects = np.zeros(4)
        for w, days, effect in self.scenarios(date.year):
            mask = (days >= t) & (days < t+30)
            n = mask.sum()
            # Model 1 to 4 exposures. Use the closest event as a fallback
            # in very sparse parts of the template.
            j = min(3, max(0, n-1))
            weights[j] += w
            if n:
                effects[j] += w*effect[mask].mean()
            else:
                effects[j] += w*effect[np.argmin(abs(days-t-15))]
        return np.r_[weights/weights.sum(), effects/np.maximum(weights, 1e-10)]

    def transform(self, dates):
        return np.stack([self.features(d) for d in dates])


def combine(p, features, race_effect=.7, uncertainty=.13):
    # p is P(statusId == 1) in one race. Average the probability of
    # all-clean runs across plausible schedules. Weak positive conditional
    # correlation between races (persistent car quality) via a beta mixture.
    weights, effects = np.split(features, 2, axis=1)
    p = np.asarray(p).reshape(-1, 1).clip(.002, .998)
    per_race = expit(logit(p) + race_effect*6*effects)
    k = np.arange(4)[None, None, :]
    term = (per_race[:, :, None] + uncertainty*k)/(1 + uncertainty*k)
    joint = np.prod(np.where(k <= np.arange(4)[None, :, None], term, 1), axis=2)
    return (weights*joint).sum(axis=1)
