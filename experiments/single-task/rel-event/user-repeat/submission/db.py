"""Read just the columns used by the repeat-attendance model."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path('/input/relbench/rel-event')
CUTOFF = pd.Timestamp('2012-11-29')
VAL_TIME = pd.Timestamp('2012-11-21')
DAY = pd.Timedelta(1, unit='D')
WEEK = 7 * DAY


@dataclass
class Tables:
    users: pd.DataFrame
    attendance: pd.DataFrame
    friends: pd.DataFrame
    interest: pd.DataFrame
    hosts: pd.DataFrame
    # Also include events for which no attendee has a resolvable user ID.
    event_times: pd.Series

    def as_of(self, when):
        u = self.users.loc[self.users.joinedAt <= when]
        # The primary keys in rel-event are dense in joinedAt order.
        assert np.array_equal(u.index.to_numpy(), np.arange(len(u)))
        a, f, i, h = self.attendance, self.friends, self.interest, self.hosts
        return Tables(
            u,
            a.loc[(a.start_time <= when) & (a.user < len(u))],
            f.loc[(f.user < len(u)) & (f.friend < len(u))],
            i.loc[(i.timestamp <= when) & (i.user < len(u))],
            h.loc[(h.start_time <= when) & (h.user_id < len(u))],
            self.event_times.loc[self.event_times <= when],
        )


def load(through=CUTOFF):
    root = ROOT / 'db'
    u = pd.read_parquet(root / 'users.parquet').set_index('user_id')
    # user_friends is a static table. Degree counts also include links to
    # unidentified friends. The graph itself uses only resolved endpoints.
    f = pd.read_parquet(root / 'user_friends.parquet')
    u['degree'] = f.groupby('user').size()
    f = f.dropna().astype('int64').reset_index(drop=True)
    a = pd.read_parquet(root / 'event_attendees.parquet')
    event_times = a.groupby('event').start_time.min()
    a = a.dropna().rename(columns={'user_id': 'user'}).astype({'user': int, 'event': int})
    a = a.reset_index(drop=True)
    a['positive'] = a.status.isin(['yes', 'maybe'])
    i = pd.read_parquet(root / 'event_interest.parquet', columns=['user', 'timestamp', 'event', 'invited'])
    i = i.dropna(subset=['user']).astype({'user': int})
    h = pd.read_parquet(root / 'events.parquet', columns=['user_id', 'start_time'])
    h = h.dropna().astype({'user_id': int})
    return Tables(u, a, f, i, h, event_times).as_of(through)


def task_labels(through):
    """Provided examples whose entire forward interval has been observed."""
    base = ROOT / 'tasks/user-repeat'
    splits = ('train', 'val') if through >= VAL_TIME + WEEK else ('train',)
    df = pd.concat([pd.read_parquet(base / f'{k}.parquet') for k in splits],
                   ignore_index=True)
    return df.loc[df.timestamp + WEEK <= through]


def historical_examples(db, when):
    """Single-date validation labels, matching UserRepeatTask.make_table."""
    assert when + WEEK <= CUTOFF
    a = db.attendance
    eligible = a.loc[(a.start_time > when - 2*WEEK) & (a.start_time <= when) & a.positive, 'user']
    u = db.users.index[db.users.joinedAt <= when]
    y = a.loc[(a.start_time > when) & (a.start_time <= when + WEEK)].groupby('user').positive.max()
    y = y.loc[y.index.isin(eligible) & y.index.isin(u)]
    return y.astype(int).rename('target').reset_index().assign(timestamp=when)
