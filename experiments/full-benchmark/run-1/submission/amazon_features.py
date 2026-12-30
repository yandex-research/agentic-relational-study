"""A bidirectional temporal view of the review graph.  Indexing is by
entity id; no aggregates are taken over sets of forecast questions."""
from amazon_data import *


class Segments:

    def __init__(self, key):
        # Index of each non-empty run and corresponding entity.
        self.start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
        self.end = np.r_[self.start[1:], len(key)] - 1
        self.n = (self.end - self.start + 1).astype('float32')
        self.ids = key[self.start]
        self.key = key

    def sum(self, v):
        return np.add.reduceat(v, self.start, dtype=np.float32)

    def mean(self, v):
        return self.sum(v) / self.n

    def std(self, v):
        x = v.astype(np.float32, copy=False)
        return np.sqrt(np.maximum(0, self.mean(x * x) - self.mean(x)**2))

    def max(self, v):
        return np.maximum.reduceat(v, self.start)

    def min(self, v):
        return np.minimum.reduceat(v, self.start)

    def nunique(self, v):
        key = self.key.astype(np.int64) * (1 << 32) + v
        return np.bincount(np.searchsorted(self.ids, (np.unique(key) >> 32)),
            minlength=len(self.n)).astype(np.float32)

    def rolling(self, v):
        # Aggregations that do not assume any within-day ordering
        return self.mean(v), v[self.end]

    def changes(self, v):
        diff = v != np.roll(v, 1)
        diff[self.start] = True
        return diff


def count(k, size, w=None):
    return np.bincount(k, weights=w, minlength=size).astype('float32')


def int_count(k, size):
    return np.bincount(k, minlength=size).astype('int32')


def prep(a):
    a.by_u = a.u.argsort(kind='stable').astype('int32')
    a.by_p = a.p.argsort(kind='stable').astype('int32')
    # Number reviewed on the same day. Stationarity & burstiness often
    # distinguish a reviewer who is catching up on a backlog from a regular.
    for key, order, pre in [(a.u, a.by_u, 'u'), (a.p, a.by_p, 'p')]:
        s = Segments(key[order])
        change = s.changes(a.t[order])
        ix = change.cumsum() - 1
        k = int_count(ix, ix[-1] + 1)
        v = np.empty(len(order), dtype=np.int32)
        v[order] = k[ix]
        a.rev[pre + 'Burst'] = v
        del ix, v, k
    a.rev['loglen'] = np.log1p(a.rev['txtlen'].astype('float32'))
    a.rev['low'] = (a.rev['rating'] <= 3)
    a.rev['five'] = (a.rev['rating'] == 5)
    # Global review totals for a local trend index
    a.vol = np.bincount(a.t, minlength=day(B.cut) + 1).cumsum()
    log('prepared arrays')


class Slice:

    def __init__(self, a, timestamp):
        self.a = a
        self.timestamp = timestamp
        self.t = t = day(timestamp)
        self.h = h = int(np.searchsorted(a.t, t, side='right'))
        self.latest = q = int(np.searchsorted(a.t, t - 91, side='right'))
        self.freq = {}
        for k, key, size in [('p', a.p, a.np), ('u', a.u, a.nu)]:
            v = key[:h]
            v1 = key[q:h]
            n = count(v, size)
            n91 = count(v1, size)
            avg = lambda arr: count(v, size, arr[:h]) / n.clip(1)
            m = np.full(size, -1, np.int32)
            m[v] = a.t[:h]
            first = m.copy()
            first[v[::-1]] = a.t[:h][::-1]
            self.freq[k] = dict(N=n, recent=n91, age=t - first, since=t - m, rating=avg(a.rev['rating']),
                verified=avg(a.rev['verified']),
                  logtxt=avg(a.rev['loglen']), price=avg(a.rev['price']), rate=n / (t - first + 30),
                      activity=n91 / (n + 1), new=(t - first < 91), distinct=avg(1 / a.rev[k + 'Burst'][:h]))

    def construct(self, user):
        t = self.t
        a = self.a
        w = a.by_u if user else a.by_p
        order = w[w < self.h]
        if user:
            # Keep all users with recent activity for the churn and spend models.
            order = order[self.freq['u']['recent'][a.u[order]] > 0]
        tt = t - a.t[order]
        key = (a.u if user else a.p)[order]
        other = (a.p if user else a.u)[order]
        g = Segments(key)
        n = g.n
        ids = g.ids
        first = tt[g.start].astype('float32')
        last = tt[g.end].astype('float32')
        span = first - last
        levels = [1, 3, 7, 14, 21, 30, 45, 60, 75, 91, 120, 150, 182, 273, 365, 455, 546, 730, 1092]
        day0 = g.changes(tt)
        nd = g.sum(day0)
        bet = np.maximum(0, np.roll(tt, 1) - tt)
        bet[g.start] = 0
        f = {'N': n, 'first': first, 'last': last, 'span': span, 'days': nd, 'perDay': n / nd,
            'perYear': n / (first + 91) * 365,
           'daysYr': nd / (first + 91) * 365, 'speed': n / (span + 7), 'rate': nd / (span + 7),
               'ndShare': nd / n, 'kcore': np.abs(n - 5),
           'meanGap': span / np.maximum(1, nd - 1), 'stdGap': g.std(bet), 'maxGap': g.max(bet),
               'avgAgo': g.mean(tt), 'stdAgo': g.std(tt),
           'newness': last / (first + 1), 'lost': last * nd / (span + 5), 'lost2': last * n / (span + 15),
               'lost3': last / (g.max(bet) + 2),
           'weak': (nd + 5) / (first + 1)**.7}
        for i in [1, 2, 3, 4, 7, 14, 30, 90, 365]:
            f['lastN' + str(i)] = np.where(n > i, tt[np.maximum(g.end - i, 0)], -1)
            if i >= 4:
                f['recentN' + str(i)] = np.where(n > i, tt[np.maximum(g.end - i, 0)] - last, -1)
        positions = np.flatnonzero(day0)
        es = np.cumsum(nd.astype(int)) - 1
        for i in [1, 2, 4, 8]:
            age = tt[positions[np.maximum(0, es - i)]]
            f['day' + str(i)] = np.where(nd > i, age, -1)
            f['gap' + str(i)] = np.where(nd > i, age - last, -1)
        for w in levels:
            m = tt < w
            f['n' + str(w)] = nw = g.sum(m)
            if w in [7, 14, 30, 45, 60, 91, 182, 365, 730]:
                f['d' + str(w)] = nwday = g.sum(day0 & m)
                f['spd' + str(w)] = nw / (first + 1).clip(1, w)
                f['share' + str(w)] = nw / n
                f['gaprate' + str(w)] = (nwday + 1) / (np.minimum(first, w) + 4)
                f['burst' + str(w)] = nw / nwday.clip(1)
                f['lift' + str(w)] = (nw + .5) * (first + w) / ((n + 1) * w)
        for w in [7, 30, 91, 365]:
            nw = f['n' + str(w)]
            prior = g.sum((tt >= w) & (tt < 2 * w))
            f['prior' + str(w)] = prior
            f['change' + str(w)] = (nw + 1) / (prior + 1)
            f['relative' + str(w)] = (nw + 1) / (1 + (n - nw) / ((first / w).clip(1)))
        for w in [4, 15, 32, 63, 100, 180, 360, 720]:
            kernel = np.exp(-np.arange(t + 1) / w).astype('float32')[tt]
            ew = f['e' + str(w)] = g.sum(kernel)
            f['eRate' + str(w)] = ew / (1 - np.exp(-(first + 5) / w))
            if w in [15, 63, 180, 360]:
                f['ed' + str(w)] = g.sum(kernel * day0)
                f['epct' + str(w)] = ew / n
                f['erel' + str(w)] = ew * (first + 1) / (w * n)
        f['momentum'] = (f['e15'] + 1) / (f['e100'] + 4)
        f['momentum2'] = (f['e63'] + .6) / (f['e360'] + 2)
        # Weekly/monthly regularity and the pattern in matching seasons.
        for w in [7, 30, 91, 365]:
            bucket = tt // w
            diff = g.changes(bucket)
            cnt = f['per' + str(w)] = g.sum(diff)
            f['ndaily' + str(w)] = n / cnt
            f['freq' + str(w)] = cnt / (1 + first / w)
            f['elapsed' + str(w)] = (first + 1) / (cnt + .1)
            if w in [30, 91]:
                block = Segments((key.astype(np.int64) << 16) + bucket)
                f['largest' + str(w)] = np.maximum.reduceat(block.n, np.cumsum(cnt.astype(int)) - cnt.astype(int))
                f['sq' + str(w)] = np.add.reduceat(block.n**2,
                    np.cumsum(cnt.astype(int)) - cnt.astype(int)) / (n * n)
        for i in [1, 2]:
            around = tt - 365 * i
            f['season' + str(i)] = g.sum((around < 0) & (around >= -91))
            f['prevseason' + str(i)] = g.sum((around >= 0) & (around < 91))
            f['swing' + str(i)] = (1 + f['season' + str(i)]) / (1 + f['prevseason' + str(i)])
        f['weekend'] = g.mean(((t - tt + 1) % 7) >= 5)
        f['weekend91'] = g.sum((((t - tt + 1) % 7) >= 5) & (tt < 91)) / f['n91'].clip(1)
        # Current pace estimates in units of reviews per quarter.
        n91 = f['n91']
        d91 = f['d91']
        scale = n91.clip(1)
        for j in [1, 2, 3, 4, 5, 6, 7, 8]:
            w = (tt // 91) == j
            f['q' + str(j)] = g.sum(w)
            if user:
                f['qd' + str(j)] = g.sum(w & day0)
        active = f['q1'] + f['q2'] + f['q3']
        f['mom91'] = (n91 + 1) / (active + 3)
        f['trend91'] = (n91 + f['q1'] + 1) / (f['q2'] + f['q3'] + 1)
        f['prev90d'] = g.sum((tt >= 91) & day0)
        f['npre'] = n - n91
        f['nseason'] = g.sum((tt % 365) >= 274)
        f['seasonratio'] = (f['nseason'] + .5) / (n + 2)
        recent = tt < 91
        ri = order[recent]
        gr = Segments(key[recent])
        hit = np.searchsorted(ids, gr.ids)
        def align(values, base=-1):
            zz = np.full(len(n), base, np.float32)
            zz[hit] = values
            return zz
        # Styles, ratings and purchase-price summaries
        burst = 'uBurst' if user else 'pBurst'
        for k, raw in a.rev.items():
            x = raw[order]
            f['all_' + k] = g.mean(x)
            f['r_' + k] = align(gr.mean(x[recent]))
            if user:
                f['end_' + k] = x[g.end]
            if k in ['rating', 'price', 'txtlen', 'sumlen', 'verified', 'loglen', burst]:
                f['std_' + k] = g.std(x)
                f['lo_' + k] = g.min(x)
                f['hi_' + k] = g.max(x)
                f['rmax_' + k] = align(gr.max(x[recent]))
                f['rmin_' + k] = align(gr.min(x[recent]))
                f['ew_' + k] = g.sum(x * np.exp(-tt.astype(np.float32) / 32)) / (f['e32'] + .01)
                if user:
                    f['start_' + k] = x[g.start]
        rawp = a.rev['price'][order]
        for w in [7, 30, 60, 91, 182, 365, 730]:
            if user:
                f['spend' + str(w)] = g.sum(rawp * (tt < w))
                f['avgprice' + str(w)] = f['spend' + str(w)] / f['n' + str(w)].clip(1)
            if w in [30, 91, 365]:
                nver = f['ver' + str(w)] = g.sum((tt < w) & a.rev['verified'][order].astype(bool))
                f['vrt' + str(w)] = nver / f['n' + str(w)].clip(1)
                f['unver' + str(w)] = f['n' + str(w)] - nver
        f['shortReview'] = g.mean(a.rev['txtlen'][order] <= 20)
        f['longReview'] = g.mean(a.rev['txtlen'][order] >= 500)
        f['logmeanprice'] = g.mean(np.log1p(rawp))
        f['lateRate'] = f['n91'] / (1 + f['last'])
        f['prevDays'] = nd - d91
        # Neighbor statistics in the bipartite graph measured at snapshot time.
        for k, entry in self.freq['p' if user else 'u'].items():
            vals = entry[other]
            f['peer' + k] = g.mean(vals)
            f['neighbor' + k] = align(gr.mean(vals[recent]))
            if k in ['N', 'recent', 'age', 'rate', 'rating', 'verified', 'price']:
                f['maxpeer' + k] = g.max(vals)
                f['minpeer' + k] = g.min(vals)
                f['stdpeer' + k] = g.std(vals)
                if user:
                    f['lastpeer' + k] = vals[g.end]
            if k in ['N', 'recent', 'rate']:
                f['logpeer' + k] = g.mean(np.log1p(vals))
        peerage = self.freq['p' if user else 'u']['age'][other] - tt
        f['delay'] = g.mean(peerage)
        f['logdelay'] = g.mean(np.log1p(peerage))
        f['initial'] = g.mean(peerage == 0)
        f['fresh'] = g.mean(peerage < 30)
        f['init91'] = align(gr.mean(peerage[recent] == 0))
        f['fresh91'] = align(gr.mean(peerage[recent] < 30))
        f['peerLow'] = g.mean(self.freq['p' if user else 'u']['N'][other] < 5)
        f['peerHigh'] = g.mean(self.freq['p' if user else 'u']['N'][other] >= 50)
        f['sameReviewer'] = g.mean(g.changes(other))
        f['unique'] = g.nunique(other)
        f['repeats'] = n - f['unique']
        f['repeatRatio'] = f['repeats'] / n
        f['recentUnique'] = align(gr.nunique(other[recent]))
        if user:
            for k, raw in a.names.items():
                f['name_' + k] = raw[ids]
            for k in ['authorfreq', 'cat2freq', 'titlelen', 'desclen', 'html', 'cate', 'best', 'children',
                'textbook', 'christian', 'is_series', 'is_edition', 'is_cd', 'is_school', 'is_kid', 'is_xmas',
                'visit', 'percentile', 'authorpr', 'catpr', 'bookser', 'ref', 'titlefreq', 'rootfreq']:
                v = a.product[k][other]
                f['product_' + k] = g.mean(v)
                if k in ['cate', 'textbook', 'children', 'is_series', 'percentile', 'best', 'visit', 'html']:
                    f['lastprod_' + k] = v[g.end]
                    f['recentprod_' + k] = align(gr.mean(v[recent]))
            for k, vals in [('author', a.author), ('broad', a.broad), ('genre', a.genre)]:
                va = vals[other]
                f[k + 'Distinct'] = g.nunique(va)
                f[k + 'Saving'] = 1 - f[k + 'Distinct'] / n
                f[k + 'Recent'] = align(gr.nunique(va[recent]))
                f[k + 'Switch'] = g.mean(g.changes(va))
                f[k + 'Last'] = va[g.end] if k != 'author' else a.product['authorfreq'][other[g.end]]
                f[k + 'match'] = g.sum(va == va[g.end][np.repeat(np.arange(len(n)), n.astype(int))])
            for w in [15, 63, 180, 360]:
                f['ewspend' + str(w)] = g.sum(rawp * np.exp(-tt.astype(np.float32) / w))
            total = f['total'] = g.sum(rawp)
            f['perDayPrice'] = total / nd
            f['recentDayPrice'] = f['spend91'] / d91.clip(1)
            f['avgSeason'] = total / f['per91']
            f['yrSpend'] = g.sum(rawp * ((tt >= 274) & (tt < 365)))
        else:
            for k in ['kindle', 'amazon', 'reader', 'customer', 'namelen', 'namecount']:
                v = a.names[k][other]
                f['reader_' + k] = g.mean(v)
            f['seasonalShare'] = (f['q3'] + f['q7'] + .5) / (1 + f['n730'])
        return ids, f

    def product_context(self, ids, f):
        # Include the entire product catalogue, also supporting cold starts.
        a = self.a
        n = a.np
        out = a.product.copy()
        out['genre'] = a.genre
        out['broad'] = a.broad
        for k, v in f.items():
            out[k] = np.full(n, -1, np.float32)
            out[k][ids] = v
        def get(k):
            return np.maximum(out[k], 0)
        for k, group in [('brand', a.author), ('root', a.root), ('book', a.book), ('broad', a.broad),
            ('cat', a.genre)]:
            def lift(a):
                return np.bincount(group, weights=a)[group].astype('float32')
            size = lift(np.ones(n))
            present = lift(get('N') > 0)
            out[k + '_known'] = present
            out[k + '_published'] = present / size
            out[k + '_active'] = lift(get('n91') > 0)
            out[k + '_debut'] = lift((out['first'] >= 0) & (out['first'] < 91))
            for j in ['N', 'n30', 'n91', 'q1', 'q2', 'q3', 'q4', 'n365', 'e100', 'nseason']:
                pooled = out[k + '_' + j] = lift(get(j))
                if j in ['N', 'n91', 'n365', 'n30']:
                    out[k + '_other' + j] = pooled - get(j)
                    out[k + '_share' + j] = get(j) / (pooled + .5)
                    out[k + '_avg' + j] = pooled / present.clip(1)
            recent = out[k + '_n91']
            out[k + '_trend'] = (recent + 2) / (out[k + '_q1'] + 2)
            out[k + '_trend2'] = (out[k + '_n30'] + .67) / (recent + 2)
            out[k + '_annual'] = (recent + 2) / (out[k + '_q4'] + 2)
            out[k + '_seasonal'] = (out[k + '_q3'] + 3) / (out[k + '_q4'] + 3)
            if k in ['brand', 'broad', 'cat']:
                out[k + '_qtr'] = (out[k + '_q3'] + 1) / (out[k + '_n365'] + 2)
                out[k + '_vintage'] = lift(get('first')) / present.clip(1)
                out[k + '_rating'] = lift(get('all_rating') * get('N')) / out[k + '_N'].clip(1)
                out[k + '_verified'] = lift(get('all_verified') * get('N')) / out[k + '_N'].clip(1)
                out[k + '_deltaRat'] = out['all_rating'] - out[k + '_rating']
        return out

    def filltime(self, f):
        t = self.t
        vol = self.a.vol
        total = vol[t] - vol[t - 91]
        seas = (self.timestamp.dayofyear - 1) / 365.25
        for key, z in dict(time=t, month=self.timestamp.month, season=np.sin(2 * np.pi * seas),
            cos=np.cos(2 * np.pi * seas),
                          volume=total, growth=total / (vol[t - 91] - vol[t - 182]),
                              recent=(vol[t] - vol[t - 30]) / total,
                              global_annual=total / (vol[t - 365] - vol[t - 456])).items():
            f['date_' + key] = np.full(len(f['N']), z, np.float32)


def generate():
    root = WORK / 'ama_feat'
    root.mkdir(exist_ok=True, parents=True)
    stamps = sorted(pd.to_datetime(B.train('item-churn').timestamp.unique()))[-14:] + [B.cut]
    files = [(root /f'{i}_users.parquet', root /f'{i}_items.parquet') for i in range(len(stamps))]
    from audience import prepare, audience
    a = load()
    prep(a)
    prepare(a)
    for (uf, pf), ts in zip(files, stamps):
        sl = Slice(a, ts)
        for user, path in [(True, uf), (False, pf)]:
            ids, f = sl.construct(user)
            if not user:
                f = sl.product_context(ids, f)
                ids = np.arange(a.np)
            sl.filltime(f)
            if user:
                aid, extra = audience(a, ts)
                assert np.array_equal(aid, ids)
                f.update(extra)
                del extra
            data = pl.DataFrame({k: np.asarray(v, dtype='float32') for k,
                v in f.items()}).with_columns(Id=pl.Series(ids))
            log(ts.date(), path.name, data.shape)
            data.write_parquet(path, compression_level=1)
            del data, f
        del sl
    return stamps, files
