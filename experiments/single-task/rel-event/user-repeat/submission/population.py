"""Historical customer population and local opportunity estimates."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from db import DAY


# Broad markets, refined for some common population centres. The location
# strings are free text, and missing for many of the older accounts.
TIME_ZONES = {-300: 0, -240: 0, 420: 1, 240: 2, -480: 3, -420: 3,
              -360: 4, 480: 5, 330: 6, 60: 7, -180: 8}
CENTRES = {
    10: 'Yog|Jog|Djok|Bantul|Sleman', 11: 'Medan', 12: 'Phnom|Cambodia',
    13: 'Los Angeles', 14: 'San Francisco|Oakland|San Jose |Berkeley',
    15: 'Toronto|Ontario', 16: 'Santo Domingo|Dominican Republic',
    2: 'Mauritius', 17: 'Georgia|Tbilisi', 18: 'Phoenix|Tempe|Arizona',
}
N_AREAS = 19


def areas(u):
    region = u.timezone.map(TIME_ZONES).fillna(9).astype(int)
    locations = u.location.fillna('')
    for number, pattern in CENTRES.items():
        region.loc[locations.str.contains(pattern, case=False)] = number
    return region.to_numpy()


def col_sum(m):
    return np.asarray(m.sum(axis=0)).ravel()


def row_sum(m):
    return np.asarray(m.sum(axis=1)).ravel()


def count_by(key, n, weights=None):
    return np.bincount(key, weights, minlength=n).astype(float)


class Population:
    """Everything here is computed on a frozen database, without a query list."""

    def __init__(self, snapshot, when):
        self.db = snapshot
        u, a, f, i = snapshot.users, snapshot.attendance, snapshot.friends, snapshot.interest
        self.n = n = len(u)
        self.since_join = ((when - u.joinedAt) / DAY).to_numpy()
        self.age = (2012 - u.birthyear).clip(12, 65).to_numpy()
        self.region = areas(u)
        self.tz = pd.factorize(u.timezone.fillna(-999))[0]

        self.graph = csr_matrix((np.ones(len(f)), (f.user, f.friend)), shape=(n, n))
        self.known = row_sum(self.graph)
        degree = u.degree.to_numpy()
        # Quite a few lists look truncated down to known edges.
        self.degree = np.where(np.isnan(degree) | (degree < 60),
                               np.maximum(70., 80.*self.known), degree)
        self.hosted = count_by(snapshot.hosts.user_id, n)
        self.interests = count_by(i.user, n)
        self.invites = count_by(i.user, n, i.invited)
        self.interest_age = ((when - i.timestamp) / DAY).to_numpy()

        self.uid = a.user.to_numpy()
        self.event = pd.factorize(a.event)[0]
        self.lag = ((when - a.start_time) / DAY).to_numpy()
        self.week = (self.lag // 7).astype(int)
        self.pos = a.positive.to_numpy(dtype=float)
        self.no = (a.status == 'no').to_numpy(dtype=float)
        self.invited = a.status.eq('invited').to_numpy()
        self.positives = self.by_user(self.pos)
        self.negatives = self.by_user(1. - self.pos)
        self.total = self.positives + self.negatives
        self.active = np.flatnonzero(self.total > 0)
        self.recent_yes = self.by_user(self.pos * (self.lag < 21)) > 0

        # Number of distinct active weeks and weeks with any positive RSVP.
        wk_key = self.uid + n * self.week
        self.weeks = count_by(np.unique(wk_key) % n, n)
        self.yes_weeks = count_by(np.unique(wk_key[self.pos > 0]) % n, n)
        self.last = self.recency(self.pos >= 0)
        self.first = np.zeros(n)
        np.maximum.at(self.first, self.uid, self.lag)

    def by_user(self, values):
        return count_by(self.uid, self.n, values)

    def recency(self, mask):
        t = np.full(self.n, 300.)
        np.minimum.at(t, self.uid[mask], self.lag[mask])
        return t

    def group_profile(self, groups):
        # For profile regressions use other members of the group, not self.
        def others(x):
            return np.bincount(groups, x)[groups] - x.astype(float)
        pos, neg = others(self.positives), others(self.negatives)
        members = others(np.ones(self.n))
        participants = others(self.total > 0)
        npos = others(self.positives > 0)
        rep = others(self.positives > 1)
        multi = others(self.negatives > 2)
        return dict(
            count=members,
            rate=(pos + .5)/(pos + neg + 3.),
            freq=(npos + 1.)/(participants + 3.),
            mult=(rep + .5)/(multi + rep + 2.),
            avg_p=(pos + .5)/(participants + 1.),
            avg_n=(neg + 1.)/(participants + 1.),
            growth=(others(self.recent_yes) + .5)/(npos + 1.),
            pop=(participants + 1.)/(members + 5.),
            join=(others(self.since_join < 7) + 1.)/(members + 10.),
        )

    def market(self):
        """Use geography plus social and co-attendance votes for trend estimation."""
        x = self.region.copy()
        x[x == 13] = 3  # Pool LA with Pacific time and Toronto with Eastern.
        x[x == 15] = 0
        codes = np.eye(N_AREAS)[x]
        incidence = csr_matrix((np.ones(len(self.event)), (self.uid, self.event)),
                               shape=(self.n, self.event.max()+1))
        counts = incidence.T @ codes
        votes = self.graph @ codes + incidence @ (counts / (col_sum(incidence)[:, None]+1.5))
        strong = (votes.max(1) >= 1.1) & (votes.max(1) >= .52*votes.sum(1))
        move = np.isin(x, [0, 1, 3, 4, 5, 9]) & strong
        return np.where(move, votes.argmax(1), x)


class Opportunity:
    """Market-level calendar: estimate how much history one coming week represents."""

    def __init__(self, pop):
        self.group = group = pop.market()
        uid, event = pop.uid, pop.event
        # Count each event once per market in which it was observed.
        ea = group[uid]
        self.weight = 1./np.bincount(event*N_AREAS + ea)[event*N_AREAS + ea]
        self.ea, self.week = ea, pop.week

        def lagged(w, k):
            return count_by(ea, N_AREAS, w * (pop.week == k))

        def log_change(num, den, smoothing):
            return np.clip(np.log((num+smoothing)/(den+smoothing)), -1.25, 1.25)

        e0, e1, e2 = (lagged(self.weight, w) for w in range(3))
        p0, p1 = (lagged(pop.pos, w) for w in range(2))
        self.e21 = self.decayed_events(21.)
        baseline = self.e21 / 4.28
        self.weekly_rate = .5*baseline + .5*(e0+.55*e1+.34*e2)/1.89
        p21 = self.decayed_events(21., pop.pos)

        # Entries already present in event_interest but with no historical
        # attendance table for the event can indicate upcoming activity.
        i = pop.db.interest
        recent = pop.interest_age < 7
        pending = recent & ~i.event.isin(pop.db.event_times.index).to_numpy()

        def interest(mask, people=False):
            people_ids = i.user.to_numpy()[mask]
            return count_by(group[np.unique(people_ids) if people else people_ids], N_AREAS)

        lead = interest(pending)
        leads, visitors = interest(pending, True), interest(recent, True)
        i7, i14 = interest(recent), interest(pop.interest_age < 14)
        joined = count_by(group[pop.since_join < 7], N_AREAS)
        prev = count_by(group[(pop.since_join >= 7) & (pop.since_join < 14)], N_AREAS)
        trend = (
            .20*log_change(.60*e0 + .40*e1, baseline, 10)
            + .12*log_change(.60*p0 + .40*p1, p21/4.28, 8)
            + .09*log_change(i7, .5*i14, 15)
            + .16*log_change(lead, .26*e0, 15)
            + .12*log_change(lead, .18*i14, 10)
            + .06*log_change(joined, prev, 35)
            + .08*log_change(leads, .065*baseline, 4)
            + .08*log_change(visitors, .075*baseline, 4)
            + .05*log_change(i7, .5*baseline, 15)
        )
        self.trend = np.clip(trend[group], -.75, .75)

    def decayed_events(self, half_life, weights=None):
        w = self.weight if weights is None else weights
        return count_by(self.ea, N_AREAS, w * 2.**(-7*(self.week+.5)/half_life))

    def weeks(self, half_life):
        # An exposure clock, shrunk toward the equivalent number of weeks
        # under a constant event rate. The extra week regularizes short histories.
        stationary = half_life/(7.*np.log(2.))
        local = (self.decayed_events(half_life) + 5.*stationary) / (self.weekly_rate+5.)
        return .85 + .4*stationary + .6*local[self.group]
