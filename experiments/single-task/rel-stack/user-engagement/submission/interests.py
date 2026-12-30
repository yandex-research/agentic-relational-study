"""Profiles and language of contributors. Cross-fitted auxiliary predictors."""
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from features import as_np, changes
from content import word_matrix


def author_targets(db):
    eu, et = as_np(db.events, 'u'), as_np(db.events, 't')
    first = np.full(int(eu.max()) + 1, np.inf)
    np.minimum.at(first, eu, et)
    m = changes(eu, np.floor(et / 30))
    def cnt(test): return np.bincount(eu[test], minlength=len(first))
    dt = et - first[eu]
    year2 = (dt >= 90) & (dt <= 730)
    late = (dt >= 365) & (dt <= 1095)
    # Persistence (observed within a fixed, two year window) and a
    # separate measure of more general community participation.
    persistence = np.log1p(cnt(m & year2)) + .4 * (cnt(year2) > 0) + .3 * (cnt(late & (dt <= 730)) > 0)
    initial = np.log1p(cnt(m & (dt <= 365) & (dt > 3))) + .3 * (cnt((dt > 60) & (dt <= 365)) > 0)
    mixed = np.log1p(cnt(m & (dt <= 1095))) + .4 * (cnt(late) > 0)
    return first, persistence, initial, mixed


def oof(x, y, fit, author, alpha, weight=None, seed=0, nfold=6):
    fold = np.random.default_rng(seed).integers(nfold, size=int(author.max()) + 1)[author]
    y = y.astype('float32')
    out = np.zeros(len(y), 'float32')
    with threadpool_limits(limits=1):
        for i in range(nfold):
            v = fold == i
            tr = fit & ~v
            model = Ridge(alpha=alpha, solver='lsqr', tol=.0005, max_iter=50)
            model.fit(x[tr], y[tr], sample_weight=None if weight is None else weight[tr].astype('float32'))
            out[v] = model.predict(x[v])
    return out


def profile_scores(db, seed=0):
    users = db.users
    first, durable, initial, mixed = author_targets(db)
    # Work with the profile table (including non-contributors). Training
    # targets require a mature, observed window.
    u = as_np(users, 'Id')
    def at(arr, default=0):
        return np.pad(arr, (0, max(0, int(u.max()) + 1 - len(arr))), constant_values=default)[u]
    mature = at(first, np.inf) + 730 <= db.cutoff
    early = at(first, np.inf) + 365 <= db.cutoff
    y = at(durable)
    w = at(initial)
    profile = users.select(about=pl.col('AboutMe').fill_null('').str.replace_all('<[^>]+>', ' ').str.slice(0, 2000),
        link=pl.col('WebsiteUrl').fill_null(''), loc=pl.col('Location').fill_null(''),
        name=pl.col('DisplayName').fill_null('').str.replace_all(r'([a-z])([A-Z])', '$1 $2'))
    word = r'[a-zA-ZÀ-ſ]{2,}|\br\b'
    about = word_matrix(profile['about'], early, word, 8, bigram=True)
    link = word_matrix(profile['link'], early, r'[a-z0-9]{2,}', 6)
    loc = word_matrix(profile['loc'], early, word, 10)
    name = word_matrix(profile['name'], early, r'[a-z]{2,}', 10)
    interest = sparse.hstack([about, .5 * link, .6 * loc, .6 * name], format='csr')
    return {'bio':oof(about, w, early, u, 10, seed=seed), 'durable':oof(interest, y, mature, u, 12, seed=seed),
            'interest':oof(interest, w, early, u, 12, seed=seed), 'place':oof(loc, y, mature, u, 40, seed=seed)}


def participation(db, seed=0):
    # In contrast with the first-post scores, train on the posts of
    # experienced authors too, capping each author's influence.
    first, durable, initial, mixed = author_targets(db)
    posts = db.posts.drop_nulls('u').filter(pl.col('kind').is_in([1, 2])).sort(['u', 't', 'p'])
    u, t = as_np(posts, 'u'), as_np(posts, 't')
    k = as_np(posts, 'kind')
    number = np.arange(len(t)) - np.searchsorted(u, u)
    before = t - first[u]
    fit = (first[u] + 730 <= db.cutoff) & (before <= 730)
    fitall = (first[u] + 1095 <= db.cutoff) & (before <= 1095)
    wt = (1. / np.maximum(1, np.bincount(u[fit], minlength=len(first))[u]))**.60
    weight = (1. / np.maximum(1, np.bincount(u[fitall], minlength=len(first))[u]))**.65
    title = word_matrix(posts['title'], fit, r'[a-z]{2,}', min_df=20)
    tag = word_matrix(posts['tags'], fit, r'[^<>\s]+', min_df=15)
    body = word_matrix(posts['body'].str.slice(0, 3500), fit, r'[a-z]{2,}|\\[a-z]+|[?$`!]|\b[rxynp]\b', min_df=30)
    combined = sparse.hstack([body, .45 * title, .5 * tag], format='csr')
    outputs = {}
    # Center by question vs answer. The score should primarily measure
    # interest *within* a particular posting role.
    def demean(y, fit, w, kk):
        m = np.bincount(kk[fit], weights=(w * y)[fit]) / np.maximum(1, np.bincount(kk[fit], weights=w[fit]))
        return y - m[kk]
    outputs['habit'] = oof(combined, demean(mixed[u], fitall, weight, k), fitall, u, 22, weight, seed)
    outputs['late'] = oof(combined, demean(durable[u], fit, wt, k), fit, u, 14, wt, seed)
    outputs['early'] = oof(combined, durable[u], fit & (number == 0), u, 35, seed=seed)
    outputs['tag'] = oof(tag, demean(mixed[u], fitall, weight, k), fitall, u, 25, weight, seed)
    del combined, tag, title, body
    # Learn which sorts of comments are typical of repeat contributors.
    c = db.comments.drop_nulls('u').sort(['u', 't', 'Id'])
    cu, ct = as_np(c, 'u'), as_np(c, 't')
    cfit = (first[cu] + 730 <= db.cutoff) & (ct - first[cu] <= 730)
    com = word_matrix(c['Text'], cfit, r'[a-z]{2,}|\\[a-z]+|[?$`!@]|\b[rxynp]\b', min_df=30)
    cw = np.maximum(1, np.bincount(cu[cfit], minlength=len(first))[cu])**-.8
    cp = oof(com, durable[cu], cfit, cu, 18, cw, seed)
    return (posts.select('u', 't'), outputs), (c.select('u', 't'), {'dialog':cp})


def prepare(db, seed=0):
    db.profile_scores = profile_scores(db, seed)
    db.participation_scores = participation(db, seed)


def interest_features(x, db):
    for table, d in db.participation_scores:
        h = x.history(table)
        for name, a in d.items():
            x.add('int_' + name + '_mean', h.mean(a))
            x.add('int_' + name + '_last', h.last(a))
            x.add('int_' + name + '_first', h.first(a))
    u, t = as_np(db.users, 'Id'), as_np(db.users, 't')
    idx = np.minimum(np.searchsorted(u, x.u), len(u) - 1)
    for name, a in db.profile_scores.items():
        x.add('int_profile_' + name, np.where((u[idx] == x.u) & (t[idx] <= x.t), a[idx], 0))
