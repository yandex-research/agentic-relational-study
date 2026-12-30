"""Build supervised rolling-origin snapshots and the unlabeled catalog.

Review-dependent features at time t use review_time <= t. In the training
files only, y is the count in (t,t+91]. We create our own label tables using
the same grouping and horizon as the RelBench task. The inference snapshot
is different: generate one row for EVERY product, without reading queries.
"""
import gc
import time
from dataclasses import dataclass

from data import TEST, VAL, day, date
from meta import metadata
from features import Events, build, feat_file
from panel import panel_path
from releases import Launch, launch_file
from seasons import Seasons, season_file
from behavior import Behavior, behavior_file, trajectory_file
from publicity import publicity


@dataclass
class Splits:
    origin: int
    fast: bool = False

    @property
    def last(self):
        # Align the latest quarter with the labeled val table when refitting.
        return VAL if self.origin == TEST else self.origin - 91

    @property
    def long(self):
        # Useful for estimating new title sales from the author's backlist.
        return list(range(self.last, day('2010-01-01'), -91))

    @property
    def recent(self):
        return list(range(self.last, day('2013-01-01'), -13))

    @property
    def quarterly(self):
        return self.recent[::7]

    @property
    def dense(self):
        return self.quarterly if self.fast else self.recent[:-1]

    @property
    def medium(self):
        return self.quarterly if self.fast else self.recent[::2]

    @property
    def spaced(self):
        return self.quarterly if self.fast else self.recent[::3]


def prepare(s):
    start = time.monotonic()
    all_train = sorted(set(s.long + s.dense + s.medium + s.spaced), reverse=True)
    assert max(all_train) + 91 <= s.origin <= TEST
    snapshots = [(t, True) for t in all_train] + [(s.origin, False)]
    recent = [(t, tr) for t, tr in snapshots if t >= day('2013-01-01')]
    need = [(t, tr) for t, tr in snapshots if not (feat_file(t, tr).exists() and panel_path(t).exists())]
    meta, keys = metadata()
    def msg(task):
        print(f'{time.monotonic()-start:6.1f}s: {task}', flush=True)
    msg(f'{len(all_train)} past origins, forecasting at {date(s.origin)}')
    events = None
    if need:
        events = Events(keys, s.origin)
        for i, (t, tr) in enumerate(need):
            df = build(t, events, meta, keys, train=tr)
            path = feat_file(t, tr)
            tmp = path.with_suffix('.tmp')
            df.write_parquet(tmp, compression='lz4')
            tmp.replace(path)
            del df
            if i % 10 == 0:
                msg(f'item histories {i+1}/{len(need)}')
    subs = [(t, tr) for t, tr in recent if not (behavior_file(t, tr).exists() and trajectory_file(t, tr).exists())]
    if subs:
        b = Behavior(events or Events(keys, s.origin))
        for i, (t, tr) in enumerate(subs):
            b.generate(t, tr)
            if i % 10 == 0:
                msg(f'reviewers and trajectories {i+1}/{len(subs)}')
        del b
    del events
    gc.collect()
    subs = [(t, tr) for t, tr in recent if not season_file(t, tr).exists()]
    if subs:
        season = Seasons(s.origin)
        for t, tr in subs:
            season.generate(t, tr)
        del season
    msg('seasonality ready')
    subs = [(t, tr) for t, tr in snapshots if not launch_file(t, tr).exists()]
    if subs:
        launch = Launch(s.origin)
        for i, (t, tr) in enumerate(subs):
            launch.generate(t, tr)
            if i % 10 == 0:
                msg(f'author priors {i+1}/{len(subs)}')
        del launch
    publicity()
    gc.collect()
    msg('catalog and training data ready')
