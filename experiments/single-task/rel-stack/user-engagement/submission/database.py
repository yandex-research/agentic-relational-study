"""Load a dated Stack Exchange database and construct dated event streams."""
from pathlib import Path
import numpy as np
import polars as pl
import pandas as pd

BASE = Path('/input/relbench/rel-stack')
TASK = BASE / 'tasks/user-engagement'
TEST = '2021-01-01'
VAL = '2020-10-01'
DAY = 86400 * 10**9


def days(timestamp):
    return pd.Timestamp(timestamp).value / DAY


def dated(table, cutoff, columns=None):
    col = 'Date' if table == 'badges' else 'CreationDate'
    data = pl.scan_parquet(BASE / 'db' / (table + '.parquet')).filter(
        pl.col(col) <= pl.lit(pd.Timestamp(cutoff).to_pydatetime()).cast(pl.Datetime('ns')))
    if columns is not None:
        data = data.select(*columns, col)
    return data.with_columns((pl.col(col).cast(pl.Int64) / DAY).alias('t')).drop(col).collect()


# Badges whose award suggests some additional activity by the user. Other badges
# like Popular Question may accrue to an account even without the user visiting.
ACTIVE = ['Supporter', 'Critic', 'Informed', 'Editor', 'Citizen Patrol', 'Scholar',
          'Enthusiast', 'Fanatic', 'Caucus', 'Constituent', 'Custodian', 'Excavator',
          'Organizer', 'Tag Editor', 'Suffrage', 'Civic Duty', 'Vox Populi',
          'Reviewer', 'Electorate', 'Deputy', 'Commentator', 'Cleanup', 'Promoter',
          'Investor', 'Proofreader', 'Benefactor', 'Sportsmanship', 'Steward', 'Quorum',
          'Convention', 'Strunk & White', 'Copy Editor', 'Synonymizer', 'Refiner',
          'Talkative', 'Outspoken', 'Disciplined', 'Peer Pressure', 'Marshal']


class Database:
    def __init__(self, cutoff, text=True):
        self.cutoff = days(cutoff)
        self.users = dated('users', cutoff).sort('Id')
        self.badges = dated('badges', cutoff).drop_nulls('UserId').rename({'UserId': 'u'})
        self.votes = dated('votes', cutoff).rename({'UserId': 'u', 'PostId': 'p', 'VoteTypeId': 'kind'})
        comments = dated('comments', cutoff, ['Id', 'PostId', 'UserId', 'Text']).rename(
            {'UserId': 'u', 'PostId': 'p'})
        hcols = ['PostId', 'UserId', 'PostHistoryTypeId']
        hist = dated('postHistory', cutoff, hcols + (['Text'] if text else [])).rename(
            {'UserId': 'u', 'PostId': 'p', 'PostHistoryTypeId': 'kind'})
        posts = dated('posts', cutoff, ['Id', 'OwnerUserId', 'ParentId', 'PostTypeId']).rename(
            {'Id': 'p', 'OwnerUserId': 'u', 'PostTypeId': 'kind'})
        # Use the original markdown, not a later rendering including edits.
        if text:
            for k, name in [(1, 'title'), (2, 'body'), (3, 'tags')]:
                init = hist.filter(pl.col('kind') == k).select('p', pl.col('Text').alias(name)).unique('p', keep='first', maintain_order=True)
                posts = posts.join(init, on='p', how='left', validate='1:1')
        self.history = hist.filter(pl.col('kind') > 3).select('p', 't', 'u', 'kind')
        del hist
        posts = posts.with_columns(thread=pl.coalesce(['ParentId', 'p']))
        questions = posts.filter(pl.col('kind') == 1).select('p', pl.col('u').alias('asker'), pl.col('t').alias('qt'))
        posts = posts.join(questions, left_on='thread', right_on='p', how='left')
        self.posts = posts
        # When linking a child event to a post, don't expose information
        # about a post if it is not itself available yet.
        self._keys = posts.select('p', 'thread', 'asker', 'qt', author='u', pt='t', pkind='kind')
        self.comments = comments
        self._events()
        self._incoming()

    def _events(self):
        col = pl.col
        # 1 question, 2 answer, 3 other post, 4 comment, 5 public vote
        # (in this dump public votes with a non-null UserId are bounties).
        p = self.posts.drop_nulls('u').select('u', 't', 'p', 'thread', 'asker', 'qt',
            author='u', pt='t', pkind='kind', kind=col('kind').clip(1, 3))
        other = pl.concat([self.comments.select('u', 't', 'p', kind=pl.lit(4, pl.Int64)),
                           self.votes.select('u', 't', 'p', kind=pl.lit(5, pl.Int64))]).drop_nulls('u')
        other = other.join(self._keys, on='p', how='left').with_columns(
            [pl.when(col('pt') <= col('t')).then(col(f)).alias(f) for f in ('thread', 'asker', 'qt', 'author', 'pt', 'pkind')])
        e = pl.concat([p, other.select(p.columns)]).with_columns([
            pl.when(col('qt') <= col('t')).then(col(f)).alias(f) for f in ('asker', 'qt')])
        self.events = e.sort(['u', 't', 'kind', 'p'], maintain_order=True)
        # Accepting an answer is an action by the questioner, not the answerer.
        # Votes give only a day so wait until both posts are visible as well.
        accepts = (self.votes.filter(col('kind') == 1).join(self._keys, on='p')
                   .drop_nulls('asker').select(u='asker', t=pl.max_horizontal('t', 'qt', 'pt'),
                                             p='thread', kind=pl.lit(6, pl.Int64)))
        edits = (self.history.filter(col('kind').is_between(4, 9)).drop_nulls('u')
                 .join(self._keys, on='p', how='left')
                 .select('u', 't', 'p', kind=pl.when((col('u') == col('author')) & (col('t') >= col('pt')))
                         .then(pl.lit(7, pl.Int64)).otherwise(pl.lit(8, pl.Int64)))
                 .unique(maintain_order=True))
        active = self.badges.filter(col('Name').is_in(ACTIVE)).select('u', 't', p=pl.lit(-1, pl.Int64), kind=pl.lit(9, pl.Int64))
        self.actions = pl.concat([self.events.select('u', 't', 'p', 'kind'), accepts, edits, active]).sort(['u', 't', 'kind', 'p'])

    def _incoming(self):
        c = pl.col
        # 1-16 incoming vote types. 20 answer received, 21 comment on post,
        # 22 edit, 23 closed, 24 comment on an answer to a question of mine.
        other = pl.concat([
            self.votes.select('p', 't', 'u', 'kind'),
            self.comments.select('p', 't', 'u', kind=pl.lit(21, pl.Int64)),
            self.history.filter(c('kind').is_between(4, 10)).select('p', 't', 'u',
                kind=pl.when(c('kind') == 10).then(pl.lit(23, pl.Int64)).otherwise(pl.lit(22, pl.Int64))).unique(maintain_order=True)
        ]).join(self._keys, on='p')
        direct = other.filter((c('u') != c('author')).fill_null(True)).drop_nulls('author').select(
            u='author', t=pl.max_horizontal('t', 'pt'), p='p', kind='kind', sender='u', pt='pt', pkind='pkind')
        ans = self.posts.filter((c('kind') == 2) & (c('u') != c('asker')).fill_null(True)).drop_nulls('asker').select(
            u='asker', t=pl.max_horizontal('t', 'qt'), p='thread', kind=pl.lit(20, pl.Int64), sender='u', pt='qt', pkind=pl.lit(1, pl.Int64))
        ac = other.filter((c('kind') == 21) & (c('pkind') == 2) & (c('u') != c('asker')).fill_null(True)).drop_nulls('asker').select(
            u='asker', t=pl.max_horizontal('t', 'qt', 'pt'), p='thread', kind=pl.lit(24, pl.Int64), sender='u', pt='qt', pkind=pl.lit(1, pl.Int64))
        self.incoming = pl.concat([direct, ans, ac]).sort(['u', 't', 'kind', 'p'])


def examples(db, cutoff, validation=False, first='2011-01-01'):
    """Use only training examples with known outcomes, beginning
    in 2011. Test rows always come from the supplied file."""
    train, val = [pd.read_parquet(TASK / (x + '.parquet')) for x in ('train', 'val')]
    all_labeled = pd.concat([train, val], ignore_index=True)
    start = pd.Timestamp(cutoff)
    assert days(start) <= db.cutoff
    tr = all_labeled[(all_labeled.timestamp >= first) & (all_labeled.timestamp + pd.Timedelta(91, 'd') <= start)]
    if validation:
        assert days(start) + 91 <= days(TEST)
        pred = all_labeled[all_labeled.timestamp == start]
        assert len(pred)
    else:
        assert start == pd.Timestamp(TEST)
        pred = pd.read_parquet('/input/queries/rel-stack/user-engagement.parquet')[['timestamp', 'OwnerUserId']].copy()
        assert (pred.timestamp == start).all()
    return tr.sort_values(['timestamp', 'OwnerUserId']), pred.reset_index(drop=True)
