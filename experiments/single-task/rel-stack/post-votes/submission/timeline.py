"""Build the point-in-time event streams in the Cross Validated DB.

Day d means the UTC day starting at d. Vote timestamps are special: counted
as of d (they all occur at 00:00 in the DB). Everything else is released at
d+1. Daily joined features use *completed* days, d < the as-of date.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DB = Path('/input/relbench/rel-stack/db')
HORIZON = 91

def day(x):
    return int(np.datetime64(x, 'D').astype(int))

def date(x):
    return str(np.datetime64(int(x), 'D'))

VAL = day('2020-10-01')
TEST = day('2021-01-01')


def read(t, columns, until):
    col = 'Date' if t == 'badges' else 'CreationDate'
    x = pd.read_parquet(DB / (t+'.parquet'), columns=columns.split()+[col],
                        filters=[(col, '<=', pd.Timestamp(date(until)))])
    x['d'] = x.pop(col).values.astype('datetime64[D]').astype('int32')
    return x


def arr(col):
    return col.to_numpy(dtype=np.int32, na_value=-1)


class Stream:
    """Event-day-sorted columns for slicing as of a cutoff."""
    def __init__(self, q, d, **cols):
        i = np.argsort(d, kind='stable')
        self.q = np.asarray(q)[i].astype(np.int32)
        self.d = np.asarray(d)[i].astype(np.int32)
        for k, x in cols.items():
            setattr(self, k, np.asarray(x)[i])

    def to(self, t):
        """Number of rows strictly before t."""
        return self.d.searchsorted(t)

    def until(self, t):
        return slice(None, self.to(t))

    def between(self, a, b):
        return slice(self.to(a), self.to(b))


def since(q, d, source, mask=None):
    # Days since an event in 'source' for that thread, as of end of day d.
    gap = 50000
    qq, dd = source.q, source.d
    if mask is not None:
        qq, dd = qq[mask], dd[mask]
    keys = np.sort(qq.astype(np.int64)*gap + dd)
    target = q.astype(np.int64)*gap + d
    i = np.searchsorted(keys, target, side='right')
    delta = target - np.r_[-gap, keys][i]
    return np.minimum(delta, 9999).astype('int32')


class History:
    def __init__(self, until=VAL):
        self.until = until
        p = read('posts', 'Id ParentId OwnerUserId PostTypeId', until).sort_values('Id')
        assert np.array_equal(p.Id.values, np.arange(len(p)))
        self.np = len(p)
        self.pday, self.ptype = arr(p.d), arr(p.PostTypeId)
        self.owner = arr(p.OwnerUserId)
        self.qpost = np.flatnonzero(self.ptype == 1).astype('int32')
        self.n = len(self.qpost)
        self.qday = self.pday[self.qpost]
        # Dense local indices for questions; used only as keys, never predictors.
        self.index = np.full(len(p), -1, np.int32)
        self.index[self.qpost] = np.arange(self.n)
        parent = arr(p.ParentId)
        a = (self.ptype == 2) & (parent >= 0) & (parent < len(p))
        self.index[a] = self.index[parent[a]]
        a &= (self.index >= 0)
        self.answers = Stream(self.index[a], self.pday[a], p=np.flatnonzero(a).astype('int32'))

        def load(t, extra='', pid='PostId'):
            x = read(t, pid+' '+extra, until)
            post = arr(x[pid])
            active = (post >= 0) & (post < len(p))
            active[active] = self.index[post[active]] >= 0
            x = x[active]
            post = post[active]
            return x, post, self.index[post], arr(x.d)

        x, post, q, d = load('comments')
        self.cm = Stream(q, d, a=self.ptype[post]==2)
        x, post, q, d = load('postLinks', 'PostId', 'RelatedPostId')
        self.inc = Stream(q, d, src=arr(x.PostId))
        x, post, q, d = load('postLinks', 'RelatedPostId')
        self.out = Stream(q, d, tgt=arr(x.RelatedPostId))
        x, post, q, d = load('postHistory', 'PostHistoryTypeId')
        kind = arr(x.PostHistoryTypeId)
        k = kind >= 4
        self.h = Stream(q[k], d[k], kind=kind[k])
        x, post, q, d = load('votes', 'VoteTypeId')
        kind = arr(x.VoteTypeId)
        self.v = Stream(q, d, p=post, kind=kind, a=self.ptype[post]==2)
        up = (kind==2) & (self.ptype[post]==1)
        self.y = Stream(q[up], d[up])
        self.make_days()

    def cnt(self, q, w=None):
        return np.bincount(q, weights=w, minlength=self.n)

    def target(self, t):
        # Exactly (timestamp, timestamp + 91D], votes on questions only.
        assert t + HORIZON <= self.until
        return self.cnt(self.y.q[self.y.between(t+1, t+HORIZON+1)])

    def make_days(self):
        v, h, a, l = self.v, self.h, self.answers, self.inc
        # Aggregate across *all* answers, but keep track of days on which
        # both questions and answers got votes (often one visitor).
        act = (v.kind == 2) | (v.kind == 3)
        nd = v.d[act]
        nq = v.q[act]
        keys, inv = np.unique(nd.astype(np.int64)*self.n+nq, return_inverse=True)
        d = (keys//self.n).astype('int32')
        q = (keys%self.n).astype('int32')
        up, ans = (v.kind[act] == 2), v.a[act]
        def ct(mask):
            return np.bincount(inv[mask], minlength=len(q)).astype('int32')
        qu, au = ct(up & ~ans), ct(up & ans)
        qd, ad = ct(~up & ~ans), ct(~up & ans)
        edits = ((h.kind <= 9) | (h.kind == 50) | (h.kind == 11) | (h.kind == 36))
        promo = ((h.kind==25) | (h.kind==52))
        bump = Stream(np.r_[h.q[edits], a.q], np.r_[h.d[edits], a.d])
        age, edit = d-self.qday[q], since(q,d,bump)
        bty = since(q,d,v,v.kind==8)
        link = since(q,d,l)
        tweet = since(q,d,h,promo)
        self.days = Stream(q, d, qu=qu, au=au, qd=qd, ad=ad,
                           age=age, edit=edit, bty=bty, link=link, tweet=tweet)
