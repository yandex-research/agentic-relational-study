"""Measures of demand among other posts sharing title terms and tags."""
import re
import numpy as np
import pandas as pd
from timeline import read, arr
from features import vote_signals


class Terms:
    def __init__(self, x, pattern):
        x = x.sort_values('d', kind='stable')
        # Dictionary codes are only keys, never predictors. Aggregate only
        # over terms from versions published before each forecast origin.
        vocab = {}
        enc = []
        for s in x.Text:
            tokens = dict.fromkeys(re.findall(pattern, s.lower()))
            enc.append([vocab.setdefault(w, len(vocab)) for w in tokens][:20])
        self.vocab = len(vocab)
        self.d = arr(x.d)
        self.post = arr(x.PostId)
        self.count = np.array([len(row) for row in enc], np.int32)
        self.offset = np.cumsum(self.count, dtype=np.int32) - self.count
        self.ids = np.array([k for row in enc for k in row], np.int32)

    def asof(self, db, t):
        n = self.d.searchsorted(t)
        last = np.full(db.np, -1, np.int32)
        last[self.post[:n]] = np.arange(n)
        v = last[db.qpost]
        cnt = np.where((v>=0)&(db.qday<t), self.count[v], 0)
        rows = np.repeat(np.arange(len(cnt), dtype=np.int32), cnt)
        offset = np.cumsum(cnt) - cnt
        ids = self.ids[(self.offset[v]-offset)[rows] + np.arange(len(rows))]
        return rows, ids


class Topics:
    def __init__(self, db):
        x = read('postHistory', 'PostId PostHistoryTypeId Text', db.until)
        x = x[x.Text.notna() & (x.PostId>=0) & (x.PostId<db.np)]
        self.tags = Terms(x[x.PostHistoryTypeId.isin([3,6,9])], r'<([^<>]+)>')
        self.words = Terms(x[x.PostHistoryTypeId.isin([1,4,7])], r'[a-z0-9]+')

    def asof(self, db, t, ids):
        x = db.days
        s = x.until(t)
        q = x.q[s]
        lag = t - x.d[s]
        age = t - db.qday
        u, _, quiet, *_ = vote_signals(x, s)

        def traffic(period=730, eligible=None):
            z = (lag>0) & (lag<=period) & quiet & u
            if eligible is not None:
                z &= eligible
            return db.cnt(q[z])

        votes = traffic()
        base = age>365
        avg = np.sqrt(1+votes)-1
        # Each measure is a ratio of sums, regularized towards the site rate.
        # E.g., tendency to have popular threads, Q fraction of vote days,
        # recent vs long-term traffic, same season of previous years, and
        # how many of the topic's questions were posted recently.
        signals = [
            ('interest', base*avg, base, 25, .05),
            ('popular', base*(votes>=6), base, 8, .01),
            ('ratio', traffic(730,x.qu[s]>0), votes, 36, .12),
            ('moment', traffic(210)*(age>720), votes*(age>720), 40, .08),
            ('season', traffic(1460,((lag-1)%365)>=274)*(age>1460),
             traffic(1460)*(age>1460), 40, .08),
            ('demand', (age<=240)&(age>0), (age>0)&(age<=960), 40, .08),
            ('recent', (age<=540)&(age>0), age>0, 40, .08)]
        f = {}
        i = db.index[ids]
        for terms, prefix in [(self.tags,'tg_'), (self.words,'tt_')]:
            qid, word = terms.asof(db,t)

            def aggregate(val):
                # Exclude the current question from its own term counts.
                total = np.bincount(word, val[qid], minlength=terms.vocab)
                return (total[word]-val[qid]).clip(0)

            counts = aggregate(np.ones(db.n))
            if prefix == 'tt_':
                f['tt_freq'] = (db.cnt(qid, np.log1p(counts)) / np.maximum(db.cnt(qid), 1e-8))[i]
                rare = np.full(db.n, 1000000.)
                np.minimum.at(rare, qid, counts)
                f['tt_rare'] = rare[i]
            wt = np.minimum((counts+2.)**.35, 8) / (1 + counts/20000.)
            norm = np.maximum(db.cnt(qid, wt), 1e-8)
            for k, num, den, reg, baseline in signals:
                prior = (num.sum()+reg*baseline)/(den.sum()+reg)
                occ = (aggregate(num)+prior*reg)/(aggregate(den)+reg)
                # Weighted geometric mean of relative rates among terms.
                v = np.log(occ/prior)
                f[prefix+k] = np.exp((db.cnt(qid, wt*v)/norm)[i])
        return pd.DataFrame({k:v.astype('float32') for k,v in f.items()}).assign(id=ids)
