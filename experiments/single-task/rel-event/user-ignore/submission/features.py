"""Additional predictors of individual propensity, computed for the entire DB."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from counts import count, offset
from history import DAY
from regions import NUM, market


BASIC = ['degree', 'friends', 'older', 'joined', 'male', 'cluster', 'social_iv',
         'inter_inv', 'days', 'freq', 'recent', 'duration', 'fraction', 'date_only', 'city']
RICH = BASIC + ['week', 'response', 'very_recent', 'campaigns', 'all_time', 'iv3', 'iv14',
                'iv28', 'iv42', 'hosts', 'popular', 'co_inv', 'shows', 'series', 'solo',
                'same_day', 'repeats']


def maximum(key, x, n):
    z = np.zeros(n)
    np.maximum.at(z, key, x)
    return z


def standardize_by_market(x, g, w):
    """Normalize features w.r.t. the historical user population."""
    def mean(v):
        val = np.zeros((NUM, v.shape[1]))
        np.add.at(val, g, v * w[:, None])
        return (val / (count(g, NUM, w) + 1.e-6)[:, None])[g]

    xc = x - mean(x)
    return (xc / (.2 + np.sqrt(mean(xc ** 2)))).clip(-3, 3)


def historical_rate(x, y):
    """Ridge NB regression of observed discounted volume on user profiles.

    Fixed shape, log link. Solve by Fisher scoring; the effect of this
    fit will be strongly shrunk when combined with the count model.
    """
    n, m = x.shape
    b = np.zeros(m)
    b[0] = np.log((y.sum() + 3) / n)
    reg = 8.
    for _ in range(25):
        mu = np.exp(np.clip(x @ b, -15, 8))
        w = .6 / (.6 + mu)
        gradient = x.T @ (w * (y - mu)) - reg * b
        hessian = x.T @ ((w * mu)[:, None] * x) + np.eye(m) * reg
        step = np.linalg.solve(hessian, gradient)
        b += step / max(1., np.abs(step).max() / 2.)
        if np.max(np.abs(step)) < 1.e-4:
            break
    return np.exp((x @ b).clip(-10, 6))


def profile_score(s, g, degree, friends, cluster, ignored, total, inv24, total24):
    # In sparse histories, borrow strength from other DB users with a
    # similar profile/network. This does not use any task rows.
    u, fr, n = s.u, s.fr, s.n
    r, c = fr.nonzero()
    den = np.maximum(1., friends)
    male = u.gender.map({'male': 1., 'female': 0.}).fillna(.5).to_numpy()
    loc = u.location.fillna('missing')
    inv = count(s.i.uid, n, s.i.invited)
    log = np.log1p
    x = np.column_stack([
        log(degree / 130), log(friends), log(u.age), male,
        (u.birthyear.fillna(1989).clip(1965, 1995) - 1986) / 10,
        np.sqrt(cluster), log(maximum(r, degree[c], n) / 500),
        log((fr @ degree) / den / 400), log((fr @ friends) / den),
        u.locale.str.startswith('id'), u.locale.str.startswith('en'),
        log(loc.map(loc.value_counts())), log(s.hosts), (fr @ male) / den,
        log(fr @ inv24), log(maximum(r, inv24[c], n)), log(fr @ (total > 0)),
        log(fr @ (total - ignored)), log(inv), log(count(s.i.uid, n)), log(fr @ s.hosts),
    ])
    x = standardize_by_market(x, g, np.ones(n))
    x = np.column_stack([np.ones(n), x])
    pred = np.zeros(n)
    for region in range(NUM):
        idx = g == region
        if idx.sum() >= 2:
            pred[idx] = historical_rate(x[idx], total24[idx])
    return standardize_by_market(log(pred[:, None] * 10), g, .15 + (total > 0)).ravel()


def graph_features(s, audience, inv24):
    """Co-participants, repeat audiences and event properties."""
    n, ne = audience.shape
    a, ev = s.a, s.ev
    u, e = a.uid.to_numpy(), a.aid.to_numpy()
    weight = np.exp(-a.ago.to_numpy() / 28.)
    denom = np.maximum(count(u, n, weight), 1.e-5)
    size = audience.sum(axis=0).A1

    def avg(value):
        return count(u, n, value * weight) / denom

    def peers(x, smooth):
        others = (audience.T @ x)[e] - x[u]
        return avg(others / (size[e] - 1 + smooth))

    shows = s.i.event.value_counts().reindex(ev.index).fillna(0.).to_numpy()
    date_only = ((ev.dt.dt.hour == 0) & (ev.dt.dt.minute == 0)).to_numpy()
    ans = {
        'popular': peers((s.u.degree.to_numpy() > 2000).astype(float), 1.),
        'co_inv': peers(np.log1p(inv24), 2.),
        'solo': avg(size[e] == 1),
        'shows': avg(np.log1p(shows[e])),
        'date_only': count(u, n, date_only[e]) / np.maximum(1, count(u, n)),
        'city': count(u, n, ev.city.notna().to_numpy()[e]) / np.maximum(1, count(u, n)),
    }

    # Distinguish weekly series from invitations to many similar
    # events at once. Require multiple shared participants.
    overlap = (audience.T @ audience).tocoo()
    r, c, val = overlap.row, overlap.col, overlap.data
    mask = (val >= 3) & (r != c)
    r, c, val = r[mask], c[mask], val[mask]
    sim = (val - 1) / np.sqrt((size[r] + .5) * (size[c] + .5))
    ago = ((s.t - s.ev.dt) / DAY).to_numpy()
    gap = np.abs(ago[r] - ago[c])
    for name, select in [('series', gap > 5), ('same_day', gap < 2)]:
        best = maximum(r, sim * select, ne)
        ans[name] = maximum(u, best[e], n)
    co = (audience @ audience.T).tocsr()
    co.setdiag(0)
    co.eliminate_zeros()
    ans['repeats'] = np.log1p(co.sum(axis=1).A1 / (1 + np.diff(co.indptr)))
    return ans


def features(s):
    n, a = s.n, s.a
    u, e = a.uid.to_numpy(), a.aid.to_numpy()
    audience = csr_matrix((np.ones(len(a)), (u, e)), shape=(n, len(s.ev)))
    g = market(s, audience)
    base, rate, campaigns, regular = offset(s, g, audience)
    degree = s.u.degree.to_numpy(float)
    friends = s.u.friends.to_numpy(float)
    triangles = (s.fr @ s.fr).multiply(s.fr).sum(axis=1).A1
    cluster = triangles / (friends * (friends - 1) + 1)
    ago, inv = a.ago.to_numpy(), a.inv.to_numpy()
    total, ignored = count(u, n), count(u, n, inv)
    total24 = count(u, n, np.exp(-ago / 24))

    def decayed(days):
        return count(u, n, inv * np.exp(-ago / days))

    inv24 = decayed(24)
    profile = profile_score(s, g, degree, friends, cluster, ignored, total, inv24, total24)
    ui, ti = u[inv > 0], ago[inv > 0]
    # Number of distinct active days in the last month; maximum weekly count.
    keys = np.unique(ui[ti < 28] * 28 + ti[ti < 28].astype(int))
    days = count(keys // 28, n)
    width = 1 + int(ti.max(initial=0) / 7)
    keys, num = np.unique(ui * width + (ti / 7).astype(int), return_counts=True)
    peak = maximum(keys // width, num, n)
    short_rate = (count(ui[ti < 21], n) / 3 + .3)
    x = {
        'prior': base,
        'market': g,
        'profile': profile,
        'trend': np.log(short_rate / (rate + .3)),
        'regular': regular,
        'degree': np.log(300 + degree),
        'friends': np.log1p(friends),
        'older': ((1986 - s.u.birthyear.fillna(1986)).clip(0, 25) * .1).to_numpy(),
        'joined': np.log(6 + s.u.age.to_numpy()),
        'male': s.u.gender.map({'male': .5, 'female': -.5}).fillna(0.).to_numpy(),
        'cluster': cluster,
        'social_iv': np.log1p(s.fr @ inv24),
        'hosts': np.log1p(s.fr @ s.hosts),
        'inter_inv': np.log1p(count(s.i.uid, n, s.i.invited)),
        'days': np.log1p(days),
        'freq': np.log(.3 + inv24),
        'recent': np.log(.35 + decayed(12)),
        'duration': np.log(7 + maximum(u, ago, n)),
        'fraction': np.log((inv24 + .9) / (total24 + 1.2)),
        'week': np.log1p(peak),
        'response': np.log1p(np.maximum(0., total24 - inv24)),
        'very_recent': np.log1p(decayed(5)),
        'campaigns': np.log1p(campaigns),
        'all_time': np.log1p(ignored),
    }
    for days in (3, 14, 28, 42):
        x['iv' + str(days)] = np.log1p(count(ui[ti < days], n))
    x.update(graph_features(s, audience, inv24))
    return pd.DataFrame(x, index=s.u.index)
