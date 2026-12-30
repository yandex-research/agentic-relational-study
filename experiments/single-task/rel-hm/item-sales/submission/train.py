"""Fit residual models. Labels require a fully elapsed 7 day window."""
import gc
import time
import numpy as np
import catboost as cb
import lightgbm as lgb
import torch

from compact import SmallData
from context import readctx
from learn import cols, okdate, to_np
from net import fit
from plus import neutral
from stable import bias, enhance, styleweight


def training_days(t, split):
    if split == 0:
        dates = list(range(t - 7, 20, -2))
    elif split == 1:
        dates = [t - 7] + list(range(t - 8, 20, -2))
    else:
        dates = list(range(t - 7, 20, -3))
    return [d for d in dates if okdate(d)]


def tree_inputs(a, x, y, power, reg, features):
    sc, c = bias(a)
    target = np.log((y + c) / sc)
    w = (to_np(a, 'base') + .9)**power * np.clip(to_np(a, 'unit') / 16, .33, 4)**.38
    w *= styleweight(a, reg)
    w /= w.mean()
    test_sc, test_c = bias(x)
    def decode(z):
        return np.maximum((np.exp(z) * test_sc - test_c) / 590, 0.)
    names = cols(a)
    if features == 'no_context':
        names = [k for k in names if not k.startswith('ctx')]
    if features == 'reduced':
        # Avoid some less stationary variables (e.g. those encoding week identity).
        names = [k for k in names if not k.startswith(('ext', 'sec_', 'dep_', 'typ_',
                 'color_', 'hist', 'name_')) and not k.endswith(('vol7', 'vol0', 'medvol'))]
    assert all(k in x for k in names)
    return names, target, w, decode


def cat(a, x, y, seed, depth, iters, features='all', power=.55, reg='season'):
    names, target, w, decode = tree_inputs(a, x, y, power, reg, features)
    train = cb.Pool(a[names], target, weight=w, thread_count=9)
    test = cb.Pool(x[names], thread_count=9)
    model = cb.CatBoostRegressor(loss_function='MAE', depth=depth, iterations=iters,
                learning_rate=.087, l2_leaf_reg=3., task_type='GPU', devices='0',
                border_count=128, gpu_ram_part=.75, random_seed=seed, thread_count=9,
                verbose=False, allow_writing_files=False)
    model.fit(train)
    return decode(model.predict(test, thread_count=9))


def light(a, x, y, seed):
    names, target, w, decode = tree_inputs(a, x, y, .55, 'season', 'all')
    params = dict(objective='regression_l1', num_leaves=43, learning_rate=.073,
                  feature_fraction=.46, bagging_fraction=.85, bagging_freq=1,
                  num_threads=10, lambda_l2=2, min_data_in_leaf=150, max_bin=95,
                  verbosity=-1, force_col_wise=True, seed=seed)
    tr = lgb.Dataset(a[names], target, weight=w)
    model = lgb.train(params, tr, num_boost_round=245)
    return decode(model.predict(x[names], num_threads=9))


def train(t, seed, log=None):
    """Return a prediction for each recently active item at the forecast origin."""
    start = time.monotonic()
    x = enhance(readctx([t]))
    preds, weights = [], []

    def add(name, weight, pred):
        assert np.isfinite(pred).all() and (pred >= 0).all()
        print('%s complete, time %.1fs' % (name, time.monotonic() - start), flush=True)
        preds.append(pred)
        weights.append(weight)
        if log is not None:
            log(name, x, pred)

    for split, pct in enumerate([.29, .29, .26]):
        dates = training_days(t, split)
        assert max(dates) + 7 <= t
        a = enhance(readctx(dates, pct=pct, seed=seed + split))
        print('Training sample', split, a.shape, 'labels through day', max(dates) + 7, flush=True)
        yn = neutral(a)
        if split == 0:
            add('cat context', .08, cat(a, x, yn, seed, 7, 425))
            add('cat reduced', .07, cat(a, x, yn, seed + 1, 7, 490, 'reduced', .60))
            add('cat all seasons', .06, cat(a, x, yn, seed + 2, 7, 410, reg='all'))
        elif split == 1:
            add('cat baseline features', .08, cat(a, x, yn, seed + 3, 7, 490, 'no_context'))
            add('cat shallow', .06, cat(a, x, yn, seed + 4, 6, 525))
            ya = to_np(a, 'yadj0') + to_np(a, 'yadj1')
            add('cat daily share', .05, cat(a, x, ya, seed + 5, 7, 310, 'no_context', .60))
        else:
            add('LightGBM', .20, light(a, x, yn, seed))
        if split < 2:
            # Different feature sets and sizes; central quantiles from each model.
            for k, (width, depth, drop, extended) in enumerate([
                    (128, 2, .36, False), (64, 2, .27, True), (128, 3, .38, True)]):
                data = SmallData(a, x, yn, extended)
                pred = fit(data, seed + split * 10 + k, width, depth, drop)
                add(f'net {split}-{k}', .4 / 6, pred)
                del data
            torch.cuda.empty_cache()
        del a, yn
        gc.collect()
    return x, np.average(np.stack(preds), axis=0, weights=weights)
