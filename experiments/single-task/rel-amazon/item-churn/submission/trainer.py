"""Training plan and log-odds ensemble. The estimator interface scores a catalogue."""
import gc
import json
from scipy.special import expit, logit
import numpy as np
from pathlib import Path
from data import WORK, log
from build import BLOCKS, train_days
from learn import load_frame
from trees import boost

# Column lists frozen from development, mostly by feature importance in fits ending
# at the January 2015 split. In particular there is no inference-time selection.
COLUMNS = json.loads(Path(__file__).with_name('columns.json').read_text())


def calendar(last):
    monthly = train_days(last, 8)
    quarterly = train_days(last, 9, [0])
    dense = sorted(monthly + train_days(last, 4, [15, 45, 76]), reverse=True)
    return {'month':monthly, 'quarter':quarterly, 'dense':dense}

# (id, column set, calendar, weight, model parameters)
TREES = [
    (1, 'tree', 'month', 1.2, dict(kind='cat', it=1550, lr=.08, depth=7, decay=500, soft=.4, l2_leaf_reg=5)),
    (2, 'tree2', 'month', 1., dict(kind='cat', it=1600, lr=.075, depth=7, decay=500, soft=0., l2_leaf_reg=5)),
    (3, 'tree3', 'month', 1., dict(kind='cat', it=1300, lr=.072, depth=8, decay=630, soft=.35, l2_leaf_reg=6)),
    (4, 'tree2', 'dense', 1., dict(kind='cat', it=1500, lr=.08, depth=7, decay=580, soft=.45, l2_leaf_reg=7)),
    (5, 'tree2', 'dense', 1., dict(kind='xgb', it=550, lr=.077, depth=7, decay=650, soft=.4, min_child_weight=520)),
    (6, 'tree', 'month', 1., dict(kind='xgb', it=520, lr=.08, depth=7, decay=450, soft=.25, min_child_weight=390)),
    (7, 'tree3', 'quarter', .7, dict(kind='xgb', it=420, lr=.075, depth=7, decay=550, soft=0.)),
]

# (column set, calendar, example half-life, event input, [(id, weight, parameters), ...])
NETS = [
    ('main', 'month', 420, True, [
        (30, 1.3, dict(shift=.9, epochs=7, heads=8, events=True, aux=.4)),
        (31, 1.3, dict(shift=.9, epochs=8, heads=12, events=True, dropout=.25, aux=.30)),
    ]),
    ('plus', 'dense', 540, True, [
        (781, 1.3, dict(shift=.88, epochs=6, heads=8, events=True, dropout=.25, aux=.4)),
        (55, 1.2, dict(shift=.8, epochs=6, heads=12, hidden=192, events=True, dropout=.20, aux=.30)),
    ]),
    ('plus', 'quarter', 650, True, [
        (12, 1., dict(shift=.9, epochs=15, heads=8, events=True)),
        (62, 1., dict(shift=.85, epochs=13, heads=12, events=True, dropout=.25, aux=.5)),
    ]),
    ('main', 'quarter', 650, True, [
        (9, 1., dict(shift=.85, epochs=14, heads=8, events=True)),
        (53, .7, dict(shift=.9, epochs=10, heads=1, events=True, dropout=.25)),
    ]),
    ('old', 'month', 650, 'panel', [
        (71, .8, dict(shift=.7, epochs=7, heads=8, events=True, dropout=.24, aux=.35)),
        (73, .6, dict(shift=.0, epochs=6, heads=6, aux=.4)),
    ])
]


def selected_days(dates):
    all_days = []
    for _, _, d, _, _ in TREES:
        all_days.extend(dates[d])
    for _, d, _, _, _ in NETS:
        all_days.extend(dates[d])
    return sorted(set(all_days), reverse=True)


def load(ts, columns):
    return load_frame(ts, BLOCKS, ('static', 'extra'), columns=COLUMNS[columns])


def fit_trees(end, dates, seed, record):
    for k, cols, days, weight, args in TREES:
        ts = dates[days]
        x, y = load(ts, cols)
        xt, _ = load([end], cols)
        pred, _ = boost(x, y, xt, ts, end, seed=seed + k, **args)
        record('tree', k, weight, logit(np.clip(pred, 1.e-10, 1 - 1.e-10)))
        del x, y, xt, pred
        gc.collect()


def fit_nets(end, dates, seed, record):
    import torch
    from neural import prepare_neural, fit_neural
    for cols, days, decay, events, runs in NETS:
        ts = dates[days]
        x, y = load(ts, cols)
        xt, _ = load([end], cols)
        log('Preparing neural model inputs', days, cols, x.shape)
        data = prepare_neural(x, xt, ts, end, decay=decay, events=events, seed=seed)
        dt_index = np.unique(y['t'].to_numpy(), return_inverse=True)[1]
        del x, xt, y
        for k, weight, args in runs:
            pred = fit_neural(data, seed=seed + k, dt_index=dt_index, **args)
            record('net', k, weight, pred[:, 0].astype(float))
        del data
        gc.collect()
        torch.cuda.empty_cache()


def train(end, dates, seed, diagnostics=False):
    scores = {'tree':[], 'net':[]}
    weights = {'tree':[], 'net':[]}
    def record(group, key, w, z):
        log('Finished', group, key)
        if not np.isfinite(z).all():
            raise ValueError('Non-finite model output')
        if diagnostics:
            np.save(WORK/f'score_{group}{key}.npy', z)
        scores[group].append(np.clip(z, -20., 20.))
        weights[group].append(w)
    fit_trees(end, dates, seed, record)
    fit_nets(end, dates, seed, record)
    xgb_cat = np.average(scores['tree'], axis=0, weights=weights['tree'])
    neural = np.average(scores['net'], axis=0, weights=weights['net'])
    return expit(.46*xgb_cat + .54*neural)
