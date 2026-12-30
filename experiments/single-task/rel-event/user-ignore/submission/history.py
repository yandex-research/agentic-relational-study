"""Local RelBench database. The temporal joins are all as of a snapshot."""
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse as sp

DB = Path('/input/relbench/rel-event/db')
DAY = pd.Timedelta(days=1)
WEEK = 7 * DAY
TEST = pd.Timestamp('2012-11-29')
VAL = pd.Timestamp('2012-11-21')


@dataclass
class Snapshot:
    t: pd.Timestamp
    u: pd.DataFrame
    fr: sp.csr_matrix
    a: pd.DataFrame
    ev: pd.DataFrame
    i: pd.DataFrame
    hosts: np.ndarray

    @property
    def n(self):
        return len(self.u)


class History:
    def __init__(self, end):
        self.end = pd.Timestamp(end)
        assert self.end <= TEST
        # RelBench user ids are consecutive indices in join-time order.
        with duckdb.connect(config={'threads': 5}) as con:
            for name in ['users', 'user_friends', 'events', 'event_interest', 'event_attendees']:
                con.sql(f"create view {name} as select * from '{DB}/{name}.parquet'")
            lim = f"timestamp '{self.end}'"
            self.users = con.sql(f'''
                select * from users where joinedAt <= {lim} order by user_id
            ''').df().set_index('user_id')
            n = len(self.users)
            assert np.array_equal(self.users.index, np.arange(n))
            assert self.users.joinedAt.is_monotonic_increasing

            # The friends table is static. A null friend still contributes
            # to the size of the social network but cannot be a graph edge.
            degree = con.sql(f'''
                select "user" as uid, count(*) as degree
                from user_friends where "user" < {n} group by 1
            ''').df().set_index('uid').degree
            self.users['degree'] = degree.reindex(self.users.index).fillna(0)
            pairs = con.sql(f'''
                select "user", friend from user_friends where "user" < {n} and friend < {n}
            ''').df().to_numpy(dtype=np.int32)
            fr = sp.csr_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=(n, n))
            fr.data[:] = 1.
            self.friends = fr.maximum(fr.T).tocsr()
            self.friends.sort_indices()

            a = con.sql(f'''
                select event, user_id as uid, start_time as dt, (status='invited')::int as inv
                from event_attendees where start_time <= {lim} and user_id < {n}
                order by start_time, event, user_id, status
            ''').df()
            self.attendees = a.astype({'event': int, 'uid': int, 'inv': int})
            i = con.sql(f'''
                select "user" as uid, event, invited, timestamp as dt
                from event_interest where timestamp <= {lim} and "user" < {n}
                order by timestamp, "user", event
            ''').df()
            self.interests = i.fillna({'event': -1}).astype({'event': int, 'uid': int})

            # Only need metadata for these three kinds of events.
            e = con.sql(f'''
                select event_id as event, start_time as dt, user_id as host, city, country, lat, lng
                from events where start_time <= {lim} and (
                    user_id < {n} or event_id in (
                        select event from event_attendees where start_time <= {lim} and user_id < {n}
                    ) or event_id in (select event from event_interest where timestamp <= {lim})
                ) order by event_id
            ''').df().set_index('event')
            e['host'] = e.host.fillna(-1).astype(int)
            self.events = e

    def examples(self, t):
        """Extra labels with the exact time inequalities in UserIgnoreTask.
        Only simulate queries for users who already exist at t.
        """
        assert t + WEEK <= self.end
        a = self.attendees
        n = self.users.joinedAt.searchsorted(t, side='right')
        future = a[(a.dt > t) & (a.dt <= t + WEEK) & (a.uid < n)]
        return future.groupby('uid').inv.sum().rename('n_inv')

    def upto(self, t):
        assert t <= self.end
        n = self.users.joinedAt.searchsorted(t, side='right')
        u = self.users.iloc[:n].copy()
        u['age'] = (t - u.joinedAt) / DAY
        fr = self.friends[:n, :n]
        u['friends'] = fr.sum(axis=1).A1

        a = self.attendees
        a = a[(a.dt <= t) & (a.uid < n)].copy().reset_index(drop=True)
        a['ago'] = (t - a.dt) / DAY
        a['aid'], events = pd.factorize(a.event, sort=True)
        e = self.events[self.events.dt <= t]
        ev = e.loc[events, ['dt', 'city', 'country', 'lat', 'lng']]
        hosts = np.bincount(e.host[(e.host >= 0) & (e.host < n)], minlength=n).astype(float)

        i = self.interests
        i = i[(i.dt <= t) & (i.uid < n)].copy().reset_index(drop=True)
        # Do not keep identities or start times of events absent at t.
        i['event_age'] = i.event.map((t - e.dt) / DAY).fillna(-1.)
        i.loc[i.event_age < 0, 'event'] = -1
        i['ago'] = (t - i.dt) / DAY
        return Snapshot(t, u, fr, a, ev, i, hosts)
