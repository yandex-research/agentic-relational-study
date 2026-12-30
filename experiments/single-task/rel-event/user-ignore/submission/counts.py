"""Weekly invitation process and empirical-Bayes probability offset."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logit

from history import DAY
from regions import NUM

WEEKS = 10


def count(ids, n, weights=None):
    return np.bincount(ids, weights=weights, minlength=n).astype(float)


def weekly_counts(s, audience):
    """Both raw counts and counts of distinct invitation campaigns.

    Several events a few days apart can have almost identical audiences.
    Count such invitations as partially redundant evidence for the rate.
    """
    keep = s.a.ago.to_numpy() < 7 * WEEKS
    a = s.a.loc[keep]
    u = a.uid.to_numpy()
    e = a.aid.to_numpy()
    inv = a.inv.to_numpy()
    week = np.floor(a.ago.to_numpy() / 7).astype(int)
    key = u * WEEKS + week
    n = s.n

    def tab(keys, weights=None):
        return count(keys, n * WEEKS, weights).reshape(n, WEEKS)

    # Form connected components of events with high audience cosine
    # similarity and start times less than a week apart.
    ago = ((s.t - s.ev.dt) / DAY).to_numpy()
    size = audience.sum(axis=0).A1
    overlap = (audience.T @ audience).tocoo()
    r, c, val = overlap.row, overlap.col, overlap.data
    ok = ((val >= 5) & (r < c) & (np.abs(ago[r] - ago[c]) < 7) &
          (val > 0.63 * np.sqrt(size[r] * size[c])))
    links = coo_matrix((np.ones(ok.sum()), (r[ok], c[ok])), shape=overlap.shape)
    _, clusters = connected_components(links, directed=False)
    campaign = key * len(ago) + clusters[e]
    all_distinct = np.unique(campaign) // len(ago)
    inv_distinct = np.unique(campaign[inv > 0]) // len(ago)
    return tab(key), tab(key, inv), tab(all_distinct), tab(inv_distinct)


def activity(s, g, volume):
    """Estimate change in local exposure, not from task rows but from the
    pace of signups and of recommendations in the timestamped interest log.
    A request for an event whose record is not yet visible is counted,
    never matched to an event outside the history.
    """
    w = 8
    vol = volume[:, :w]
    weeks = np.arange(w)
    att, req, users = s.a, s.i, s.u
    u_age = users.age.to_numpy()
    a_age = att.ago.to_numpy()
    i_age = req.ago.to_numpy()
    event_age = req.event_age.to_numpy()
    iu, au = req.uid.to_numpy(), att.uid.to_numpy()
    first = att.event.map(req.groupby('event').ago.max()).fillna(-1.).to_numpy()
    measures = {k: [] for k in ['signup', 'session', 'social', 'queue', 'inv', 'viewers', 'early']}
    for i in weeks:
        left = 7 * i
        new = (u_age >= left) & (u_age < left + 7)
        seen = (i_age >= left) & (i_age < left + 7)
        pending = seen & (event_age < left)
        early = (a_age >= left) & (a_age < left + 7) & (first >= left + 7)
        samples = {
            'signup': new,
            'session': np.unique(iu[seen]),
            'social': new & (users.friends.to_numpy() >= 3),
            'queue': iu[pending],
            'inv': iu[pending & (req.invited.to_numpy() > 0)],
            'viewers': np.unique(iu[pending]),
            'early': au[early],
        }
        for name, ids in samples.items():
            measures[name].append(count(g[ids], NUM))
    data = {k: np.stack(v, axis=1) for k, v in measures.items()}

    # Do not let weeks before a local launch dilute the reference rate.
    open_now = np.minimum(1., vol / (0.1 * vol.max(axis=1, keepdims=True) + 10))
    opened = np.maximum.accumulate(open_now[:, ::-1], axis=1)[:, ::-1]
    wt = opened[:, :-1] * np.exp(-weeks[:-1] / 3.)
    den = np.maximum(0.1, wt.sum(axis=1))

    def rel(name, smoothing, power=0.5):
        x = data[name] ** power
        avg = (x[:, 1:] * wt).sum(axis=1) / den
        return (x[:, 0] + smoothing) / (avg + smoothing + .001)

    def share(weights):
        early = (data['early'][:, :-1] * weights).sum(axis=1) / den
        total = (vol[:, :-1] * weights).sum(axis=1) / den
        return (early + .3) / (total + 5)

    # Estimate the fraction of traffic for which a recommendation can
    # already be seen in the preceding weeks. Shrink the correction.
    recent = wt * np.exp(-weeks[:-1] / 2.)
    early = np.clip(.7 * share(wt) + .3 * share(recent), 0., .7)
    ordinary = (rel('signup', 4) ** .5 * rel('session', 1.5, .6) ** .3 *
                rel('social', 3) ** .2).clip(.4, 2.)
    traffic = .5 * (rel('queue', .1) + rel('viewers', .1))
    pipeline = (traffic ** .8 * rel('inv', 1., .6) ** .2).clip(0, 2)
    change = (1 - early) * ordinary ** .2 + early * pipeline ** .62
    return change[g], opened.sum(axis=1)[g]


def regional_stats(s, g, total, inv):
    """Exposure, prior rate, and burst probabilities by market."""
    w = np.arange(WEEKS)
    decay = np.exp(-w / 3.5)

    def pool(x):
        return np.stack([count(g, NUM, row) for row in x.T], axis=1)

    volume = pool(total)
    invited = pool(inv)
    active = pool(total > 0)
    change, maturity = activity(s, g, volume)
    # Amount of opportunity present in the history relative to a
    # typical local week. Partial weeks get fractional credit.
    v = .65 * volume + .35 * invited
    seen = (v / (.15 * v.max(axis=1, keepdims=True) + 4)).clip(0, 1)
    availability = .85 * np.maximum.accumulate(seen[:, ::-1], axis=1)[:, ::-1] + .15 * seen
    f = np.exp(-w / 2.5)
    typical = (v @ f + 2) / (availability @ f + .2)
    exposure = .15 * availability + .85 * v / (typical[:, None] + .5)

    # Robust levels: geometric averaging tempers one-week market shocks.
    wt = np.exp(-w / 4)
    inv_share = (invited @ wt + 4) / (volume @ wt + 5)
    rel = wt * np.minimum(active / 80, 1.)

    def level(threshold):
        hits = pool(inv >= threshold)
        weekly = (hits + .6) / (active + 8)
        geometric = np.exp(((rel * np.log(weekly)).sum(axis=1) - .6) /
                           (rel.sum(axis=1) + .25))
        arithmetic = (hits @ wt + 1.5) / (active @ wt + 20)
        return geometric, arithmetic

    p2, _ = level(2)
    p3, mean3 = level(3)
    activity_factor = (p3 / .085) ** .29 * (p2 / .2) ** .73 * (mean3 / .085) ** .17

    # One-off campaigns can send even newcomers multiple invitations.
    # Measure this from past active user-weeks where the user had no
    # activity in the *other* historical weeks. No query table is used.
    def isolated(x, threshold):
        eligible = (x.sum(axis=1, keepdims=True) == x) & (total > 0)
        n = count(g, NUM, eligible @ decay)
        k = count(g, NUM, ((inv >= threshold) & eligible) @ decay)
        return ((k + .25) / (n + 25))[g]

    confidence = ((maturity - 1) / 2.5).clip(0, 1) * ((volume @ decay)[g] / 200).clip(0, 1)

    def burst(threshold):
        return confidence * (.6 * isolated(total, threshold) + .4 * isolated(inv, threshold))

    return dict(exposure=(exposure @ decay)[g], share=inv_share[g],
                factor=activity_factor[g].clip(.04, 1.5), change=change,
                burst2=burst(2), burst3=burst(3))


def offset(s, g, audience):
    """Forecast a conditional count probability, before residual learning.

    Use a discounted Gamma-Poisson update for ignored (invited) and other
    attendance. Include extra variance in the predictive negative binomial,
    and allow part of the future activity to come in multi-invitation bursts.
    """
    total, inv, distinct, distinct_inv = weekly_counts(s, audience)
    reg = regional_stats(s, g, total, inv)
    wt = np.exp(-np.arange(WEEKS) / 3.5)
    raw_iv = inv @ wt
    distinct_iv = distinct_inv @ wt
    x = .5 * (raw_iv + distinct_iv)
    z = .5 * ((total + distinct) @ wt)
    alpha = .31 * ((s.u.degree.to_numpy() + 300) / 1100) ** .55
    a = x + alpha
    b = z - x + alpha * (1 - reg['share']) / reg['share']
    exposure = reg['exposure'] + .70 / reg['factor'] ** .56
    scale = .9 * reg['change'] ** .7 / exposure

    def zero(shape, mean):
        return np.exp(-shape * np.log1p(mean / shape))

    r = 1. / (1. / a + .17)
    m = a * scale
    p0 = zero(r, m)
    p1 = p0 * r * m / (m + r)
    p2 = p1 * (r + 1.) * m / (m + r) / 2.
    q0 = zero(1. / (1. / b + .17), b * scale * .55)
    # No way to pass threshold with zero draws. One draw needs a
    # triple; two draws fail only if both are singles.
    prob3 = 1 - p0 - p1 * (1 - .58 * reg['burst3']) - p2 * (1 - .7 * reg['burst2']) ** 2
    active = 1 - p0 * q0
    prior = logit((prob3 / active).clip(.0002, .999))
    rate = (raw_iv + .25) / (reg['exposure'] + 1.)
    # Reliability of learning an individual correction: what fraction
    # of the modeled positives do not require a multi-invite burst?
    regular = ((1 - p0 - p1 - p2) / prob3).clip(0, 1)
    return prior, rate, distinct_iv, regular
