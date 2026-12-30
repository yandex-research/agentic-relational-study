"""Fit the ensemble and forecast the *catalog*, without access to any queries."""
import gc
import time
import numpy as np
import torch
import polars as pl
from mentions import MentionFeatures
import lexical

import chrono
import net
from blend import mix, seasonal_adjust
from cdf import train_cdf
from cold import cold_table, cold_cols, cold_features, prior
from early import early_baseline, early_cols, early_features, early_table
from publicity import publicity
from promotion import promotion_prior
from rates import baseline
from stable import established, stable_feats, stable_cols, stable_base
from table import combine, load
from traffic import Traffic
from warm import warm_cols, warm_features, warm_table


def clean():
    gc.collect()
    torch.cuda.empty_cache()


def geometric(predictions):
    x = np.stack(predictions)
    assert np.isfinite(x).all()
    return np.exp(np.mean(np.log(x.clip(1, 8000)), axis=0))


def recover(v, y, tr):
    # The specialist's domain only depends on the history of the item.
    # Store its forecasts by product id, with a neutral value outside.
    p = np.ones(len(tr.sg), dtype=np.float64)
    p[v['pid']] = y
    return p


def general(s, tr, seed):
    """All items with at least one prior review, including the long tail."""
    v = warm_features(combine([warm_table(s.origin, False, 'all')]), tr)
    out = []
    for i, (dates, cohort) in enumerate([(s.quarterly, 'all'), (s.medium, 'focus')]):
        z = warm_features(combine([warm_table(t, True, cohort) for t in dates]), tr)
        X, V = net.design(z, v, warm_cols(z))
        for j, loss in enumerate(('ordinal', 'smooth', 'ordinal')):
            y = net.train(X, V, z, v, tr, seed=seed+3*i+j, loss=loss, init=baseline,
                          deg=(.31, .39, .17)[j], epochs=10 if i == 0 else 7, bs=4096,
                          dim=256, drop=.2)
            out.append(y[-3:].mean(0))
            if s.fast: break
        del z, X, V
        clean()
        if s.fast: break
    return recover(v, geometric(out), tr)


def recent(s, tr, seed):
    """Forecaster for books in the early part of their life cycle."""
    z = early_features(combine([early_table(t) for t in s.medium]), tr)
    v = early_features(combine([early_table(s.origin, False)]), tr)
    out = []
    for i, (mode, loss) in enumerate([(0, 'ordinal'), (0, 'smooth'), (1, 'ordinal'), (1, 'smooth')]):
        if i%2 == 0:
            X, V = net.design(z, v, early_cols(z, mode))
        y = net.train(X, V, z, v, tr, seed=seed+i, loss=loss, init=early_baseline,
                      deg=(.23, .32, .3, .2)[i], epochs=7, bs=4096, drop=.20)
        out.append(y[-3:].mean(0))
        if s.fast: break
    return recover(v, geometric(out), tr)


def steady(s, tr, seed):
    z = stable_feats(combine([established(t) for t in s.medium]), tr)
    v = stable_feats(combine([established(s.origin, False)]), tr)
    out = []
    for j in range(3):
        if j<2:
            X, V = net.design(z, v, stable_cols(z, j != 0))
        y = net.train(X, V, z, v, tr, seed=seed+j, loss='smooth' if j == 1 else 'ordinal',
                      init=stable_base, deg=.28, epochs=8, bs=4096, drop=.20)
        out.append(y[-3:].mean(0))
        if s.fast: break
    return recover(v, geometric(out), tr)


def live(s, tr, seed):
    """Multiresolution review count / review composition model plus tabular NN."""
    v = warm_features(combine([chrono.history_table(s.origin, False)]), tr)
    R = chrono.trajectory_inputs(v, *chrono.get_trajectories([s.origin], tr, v, False))
    curve, panel = [], []
    for run, dates in enumerate([s.medium, s.dense]):
        z = warm_features(combine([chrono.history_table(t) for t in dates]), tr)
        X, V = net.design(z, v, chrono.chrono_columns(z, False))
        S = chrono.trajectory_inputs(z, *chrono.get_trajectories(dates, tr, z, True))
        variants = [('smooth', .30, False), ('ordinal', .32, True), ('ordinal', .1, False)]
        if run:
            variants = [('ordinal', .32, False), ('smooth', .25, True), ('ordinal', .06, True)]
        for j, (loss, deg, conv) in enumerate(variants):
            pred = chrono.fit(X, V, S, R, z, v, tr, seed=seed+j+10*run, loss=loss, deg=deg,
                              epochs=8-run, bs=4096 if not run else 8192, conv=conv)
            curve.append(pred[-3:].mean(0))
            if s.fast: break
        del S, X, V
        clean()
        X, V = net.design(z, v, chrono.chrono_columns(z, True))
        for j, loss in enumerate(['ordinal', 'smooth', 'ordinal']):
            pred = net.train(X, V, z, v, tr, seed=seed+j+10*run, loss=loss, init=baseline,
                             epochs=7, deg=(.32, .30, .15)[j], bs=4096 if not run else 6144, drop=.22)
            panel.append(pred[-3:].mean(0))
            if s.fast: break
        del X, V, z
        clean()
        if s.fast: break
    return recover(v, geometric(curve), tr), recover(v, geometric(panel), tr)


def unseen(s, tr, seed):
    """Use launch priors, text and metadata for products new to this history."""
    mentions = MentionFeatures()
    words = lexical.matrices()
    def table(t, train=True):
        f = cold_table(t, train)
        ids = f['pid'].to_numpy()
        extra = mentions.features(t, ids)
        word_stats = lexical.estimate(t, tr, words, ids)
        return pl.concat([f, pl.DataFrame(extra), word_stats], how='horizontal')
    tables = [table(t) for t in s.long]
    pub = publicity()
    def data(frames):
        z = cold_features(combine(frames))
        z.update({name:a[z['pid']] for name, a in pub.items()})
        return z
    v = data([table(s.origin, False)])
    del mentions, words
    out = []
    for i, width in enumerate([13, len(tables)]):
        z = data(tables[:width])
        X, V = net.design(z, v, cold_cols(z))
        for j, r in enumerate([0., .75, .25, 1.]):
            def offset(x, traffic, train):
                return prior(x)*r
            opts = dict(epochs=14, bs=2048, dim=256, drop=.20, seed=seed+10*i+j, init=offset)
            cdf = train_cdf(X, V, z, v, **opts)
            pred = net.train(X, V, z, v, loss='ordinal' if j in [0, 3] else 'smooth', **opts)
            out.append(np.median(cdf, axis=0))
            out.append(np.median(pred[-4:], axis=0))
            if s.fast: break
        del z, X, V
        clean()
        if s.fast: break
    return recover(v, geometric(out), tr)


def forecast(s, seed=0, debug_path=None):
    net.init_torch(seed)
    start = time.monotonic()
    tr = Traffic(s.origin)
    preds = {}
    for name, fn, shift in [('cold', unseen, 10), ('general', general, 30), ('stable', steady, 50),
                          ('launch', recent, 70), ('live', live, 90)]:
        result = fn(s, tr, seed+shift)
        if name == 'live':
            preds['trajectory'], preds['panel'] = result
        else:preds[name] = result
        clean()
        print(f'{time.monotonic()-start:6.1f}s fitting: {name} done', flush=True)
    # The launch model also learns from books with no history.
    preds['cold'] = preds['cold']**.85 * preds['launch']**.15
    if debug_path is not None:
        np.savez(debug_path, **preds)
    catalog = load(s.origin, False)
    z = {k:catalog[k].to_numpy() for k in ('pid','age','c91')}
    assert np.array_equal(z['pid'], np.arange(len(tr.sg)))
    count = mix(z, preds)
    count = seasonal_adjust(z, count, tr, s.origin)
    count = np.maximum(count, promotion_prior(s.origin))
    assert np.isfinite(count).all()
    return np.rint(count).clip(1, 8000)
