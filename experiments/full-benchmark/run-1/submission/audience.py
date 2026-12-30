"""Audience composition, retention of prior readers and buying rhythms."""
from amazon_features import Segments, count, day
from common import *


def prepare(a):
    # Successive sessions for each reviewer. Only the return indicators on
    # rows at least one full forecast horizon old are used below.
    h = a.by_u
    usr = a.u[h]
    t = a.t[h]
    new = (usr != np.roll(usr, 1)) | (t != np.roll(t, 1))
    new[0] = True
    di = np.flatnonzero(new)
    sessions = np.diff(np.r_[di, len(t)])
    gap = np.where(usr[di] != np.roll(usr[di], -1), 9999, np.roll(t[di], -1) - t[di])
    ret = np.empty(len(t), dtype=np.int8)
    ret[h] = np.repeat(gap <= 91, sessions)
    a.revisit = ret
    a.session = np.zeros(len(t), np.int8)
    a.session[h[di]] = 1
    a.extra0 = {}
    for key in ['reader', 'kindle']:
        a.extra0[key] = a.names[key][a.u]
    for key in ['cate']:
        a.extra0[key] = a.product[key][a.p]


def audience(a, ts):
    t = day(ts)
    h = np.searchsorted(a.t, t, side='right')
    lo = np.searchsorted(a.t, t - 91, side='right')
    uq = a.u[lo:h]
    pq = a.p[lo:h]
    ru = count(uq, a.nu)
    hrows = a.by_u[a.by_u < h]
    hrows = hrows[ru[a.u[hrows]] > 0]
    rows = hrows[hrows >= lo]
    key = a.u[rows]
    item = a.p[rows]
    g = Segments(key)
    g0 = Segments(a.u[hrows])
    ids = g.ids
    assert np.array_equal(ids, g0.ids)
    first = t - a.t[hrows[g0.start]]
    last = t - a.t[rows[g.end]]
    f = {}

    def put(k, z, kind=1):
        f[k + '_mean'] = g.mean(z)
        if kind >= 1:
            f[k + '_last'] = z[g.end]
        if kind >= 2:
            f[k + '_max'] = g.max(z)
            f[k + '_min'] = g.min(z)
    # Outcomes of mature reviews serve as target-smoothed estimates of
    # reader retention associated with a book/author.
    p0 = a.p[:lo]
    orig = a.revisit[:lo]
    for k, index, alpha in [('auth', a.author, 8), ('title', np.arange(a.np, dtype='int32'), 5),
        ('genre', a.genre, 18), ('broad', a.broad, 25)]:
        size = int(index.max()) + 1
        hist = index[p0]
        now = index[item]
        denom = count(hist, size)
        rate = (count(hist, size, orig) + alpha * .6) / (denom + alpha)
        put(k + 'Past', rate[now], 2 if k in ['auth', 'title'] else 1)
        rec = np.searchsorted(a.t, t - 455, side='right')
        rate2 = (count(hist[rec:], size, orig[rec:]) + alpha * rate) / (count(hist[rec:], size) + alpha)
        put(k + 'Past1', rate2[now], 1)
        past = rate[index[a.p[hrows]]]
        f[k + 'Historical'] = g0.mean(past)
    # A two-hop market profile associated with each recently reviewed book.
    # Leave out the current edge from its own neighborhood statistics.
    win = max(0, np.searchsorted(a.t, t - 365, side='right'))
    sl = slice(win, h)
    u = a.u[sl]
    p = a.p[sl]
    n = count(p, a.np)
    den = (n[item] - 1).clip(0)
    d = count(u, a.nu, a.session[sl])
    nu = count(u, a.nu)
    freq = count(u, a.nu, a.session[sl] * np.exp((a.t[sl] - t) / 120))
    style = count(u, a.nu, a.rev['verified'][sl]) / nu.clip(1)
    cate = count(u, a.nu, a.extra0['cate'][sl]) / nu.clip(1)
    for k, val in [('lnd', np.log1p(d)), ('lnn', np.log1p(nu)), ('e', np.log1p(freq)), ('casual', d < 3),
        ('bursty', d / nu.clip(1)), ('power', d >= 15), ('prf', cate), ('style', style)]:
        v = val[u]
        z = (count(p, a.np, v)[item] - val[key] + v.mean() * 5) / (den + 5)
        put('aud' + k, z, 1)
    for k, raw in [('verified', a.rev['verified']), ('series', a.rev['series']), ('school', a.rev['school']),
        ('digital', a.rev['digital']), ('gift', a.rev['gift']), ('free', a.rev['free']),
        ('stars', a.rev['stars']), ('read', a.rev['read']), ('reader', a.extra0['reader']),
        ('kindle', a.extra0['kindle'])]:
        va = raw[sl]
        z = (count(p, a.np, va)[item] - raw[rows] + va.mean() * 6) / (den + 6)
        put('ret' + k, z, 0)
    # Time since a debut/re-release and number of possible follow-up books.
    authors = a.author[item]
    all_auth = a.author[a.p[:h]]
    npb = int(a.author.max()) + 1
    book_first = np.zeros(a.np, np.int32) - 10000
    book_first[a.p[h - 1::-1]] = a.t[h - 1::-1]
    for w in [30, 91, 365]:
        start = np.searchsorted(a.t, t - w, side='right')
        xa = count(all_auth[start:], npb)
        book = count(a.p[start:h], a.np)
        releases = count(a.author[book_first > t - w], npb)
        put('new' + str(w), releases[authors], 0)
        put('other' + str(w), np.log1p(xa[authors] - book[item]), 0)
        put('share' + str(w), book[item] / xa[authors].clip(1), 0)
    # Correlation and burstiness of a user's habits within the last year.
    m = a.session[hrows] > 0
    hday = hrows[m]
    d0 = Segments(a.u[hday])
    ages = t - a.t[hday]
    gaps = np.roll(ages, 1) - ages
    gaps[d0.start] = 0
    for w in [7, 21, 45, 91, 182]:
        f['sessionProb' + str(w)] = (d0.sum((gaps <= w) & (gaps > 0)) + 1) / (d0.n + 1)
        f['sessionHaz' + str(w)] = (d0.sum((gaps > last[np.repeat(np.arange(len(ids)),
            d0.n.astype(int))]) & (gaps <= w + last[np.repeat(np.arange(len(ids)),
            d0.n.astype(int))])) + .5) / (d0.n + .5)
    f['maxStreak'] = d0.max(gaps)
    f['gmean'] = d0.mean(np.log1p(gaps))
    f['gsd'] = d0.std(np.log1p(gaps))
    f['zsession'] = (np.log1p(last) - f['gmean']) / (.5 + f['gsd'])
    # Broad genre and price profile persistence.
    for k, arr in [('cate', a.extra0['cate']), ('verified', a.rev['verified']), ('read', a.rev['read']),
        ('free', a.rev['free']), ('kindle', a.rev['digital']), ('stars', a.rev['stars'])]:
        e = np.exp(-ages.astype(np.float32) / 100)
        f[k + 'Sess'] = d0.sum(e * arr[hday])
    for k, vec in [('genre', a.genre), ('category', a.broad), ('author', a.author)]:
        pr = vec[a.p[hrows]]
        f[k + 'Matches'] = g0.mean(~g0.changes(pr))
        f[k + 'Stay'] = g.mean(~g.changes(vec[item]))
    return ids, f

