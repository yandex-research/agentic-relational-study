"""Small-sample, multi-horizon relative-performance model."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from exposure import Calendar, combine
from form import history_features, training_data
from history import get_entries, table, winter

# Two views of the driver/car pair. No numeric driver or constructor ids.
FORM = '''backing tpace dpace drating young old long_diff_speed badge jr
          safety team_driver rook strong early long_diff_place new unknown'''.split()
COMPOSITE = '''potential driver_strength early junior young agepen badge safety
               rook unknown new strong elite low rating gap_def team_driver'''.split()


def design(x, features, center, scale, interaction):
    z = (x[features].to_numpy(dtype=float)-center)/scale
    h = x.ahead.to_numpy()[:, None]
    return np.column_stack([z, interaction*z*(h-1), h])


class FormModel:
    """Horizon-local ridge regressions with season fixed effects.

    Pool adjacent horizons, but allow coefficients to change as the current
    car becomes less informative and driver potential becomes more important.
    """
    def __init__(self, train, cutoff, features, reg, decay, interaction,
                 lead_weight, rank_weight):
        self.features, self.interaction = features, interaction
        x = train[features].to_numpy(dtype=float)
        self.center = x.mean(axis=0)
        self.scale = x.std(axis=0).clip(.05)
        z = design(train, features, self.center, self.scale, interaction)
        years = train.year.to_numpy()
        fixed = np.eye(cutoff - years.min())[years - years.min()]
        mat = np.column_stack([fixed, z])
        # Auxiliary response: speed is less noisy than status and identifies
        # who is likely to finish on the lead lap. Scale to comparable units.
        y = ((1-lead_weight-rank_weight)*train.pace + .78*lead_weight*train.clean/train.races
             + .73*rank_weight*train.strength_rank).to_numpy()
        w = train.races.to_numpy()*np.exp2((years - cutoff + 1)/decay)
        penalty = np.diag([.00003]*fixed.shape[1] + [reg]*z.shape[1])
        self.beta, self.shift = [], []
        for lead in range(4):
            v = w * np.exp2(-np.abs(train.ahead.to_numpy()-lead))
            v /= v.sum()
            xw = mat.T*v
            b = np.linalg.solve(xw@mat + penalty, xw@y)[-z.shape[1]:]
            # Keep only the relative form part. Use *training* data as the
            # reference field; never center a batch of forecasts.
            self.beta.append(b)
            self.shift.append(v@(z@b))
        self.beta = np.stack(self.beta)
        self.shift = np.array(self.shift)

    def estimate(self, x):
        z = design(x, self.features, self.center, self.scale, self.interaction)
        h = x.ahead.to_numpy().clip(0, 3)
        return (z*self.beta[h]).sum(axis=1)-self.shift[h]


class Forecaster:
    def __init__(self, cutoff, entries=None, train=None, with_plan=True):
        self.origin = cutoff
        e = get_entries(cutoff) if entries is None else entries[entries.year < cutoff]
        self.entries = e
        self.state = winter(e, cutoff)
        self.drivers = table('drivers')[['driverId', 'driverRef', 'dob']].set_index('driverId')
        self.calendar = Calendar(e, cutoff, with_plan=with_plan)
        t = training_data(e, cutoff) if train is None else train[train.year < cutoff]
        self.model_a = FormModel(t, cutoff, FORM, reg=.36, decay=6, interaction=.70,
                                 lead_weight=.16, rank_weight=.26)
        self.model_b = FormModel(t, cutoff, COMPOSITE, reg=.45, decay=5, interaction=.70,
                                 lead_weight=.10, rank_weight=.34)
        self.era = e.groupby('year').full.mean().ewm(alpha=.50).mean().iloc[-1]
        # Unusual case: experienced drivers moving to a start-up. Anchor on
        # the historical rate of budget backmarkers, not the driver's old car.
        rear = t[(t.ahead == 0) & (t.low > 0) & (t.unknown == 0)]
        self.rear = (rear.clean.sum()+3)/(rear.races.sum()+30)

    def features(self, queries, mode='forecast'):
        q = queries[['date', 'driverId']].reset_index(drop=True).copy()
        q['year'] = pd.to_datetime(q.date).dt.year
        q['driver'] = q.driverId.map(self.drivers.driverRef)
        q['dob'] = q.driverId.map(self.drivers.dob)
        if q.driver.isna().any():
            raise ValueError('Unknown driver key')
        return history_features(q, self.entries, self.origin, mode=mode, state=self.state)

    def single_race(self, x):
        a, b = self.model_a.estimate(x), self.model_b.estimate(x)
        # Convert estimated relative pace to per-race lead-lap probability.
        # In older seasons even a very strong driver might not be classified.
        return self.to_probability(x, 6.3*(.55*a + .45*b))

    def to_probability(self, x, relative_logit):
        s = relative_logit - .70*x.gap_def.to_numpy() - 1.1*x.agepen.to_numpy()
        # Small secular reliability improvement across the forecast period.
        offset = logit(self.era) - .08 + .06*x.ahead.to_numpy()
        new_team = ((x.new > 0) & (x.low > 0)).to_numpy()
        shrink = new_team * (.7-.13*x.ahead.to_numpy()).clip(.2, .7)
        z = (1-shrink)*(offset+s) + shrink*(logit(self.rear)+.5*offset)
        # Soft saturation: even the best are vulnerable to accidents/failures.
        z -= .42*np.maximum(0, z-1.6)
        return expit(z)

    def predict(self, queries):
        if not len(queries):
            return np.empty(0, dtype=np.float64)
        x = self.features(queries)
        p = self.single_race(x)
        schedule = self.calendar.transform(pd.to_datetime(x.date))
        return 1 - combine(p, schedule)
