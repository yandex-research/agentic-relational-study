"""Frozen database access, output checks, seeds and tree learners."""
import os
import sys
import time
import resource
import random
from pathlib import Path

# Set these before importing any numerical libraries in a dataset process.
for k, v in dict(
    POLARS_MAX_THREADS='12', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='4',
    OMP_NUM_THREADS='10', NUMEXPR_MAX_THREADS='10',
).items():
    os.environ[k] = v
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = '/input/models/hub'
os.environ.setdefault('TRITON_LIBCUDA_PATH', '/usr/lib/x86_64-linux-gnu')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score as auc, mean_absolute_error as mae
from scipy.special import expit, logit

VAL = '--val' in sys.argv
SEED = int(os.environ.get('EVALUATION_SEED', 0))
random.seed(SEED)
np.random.seed(SEED)
pl.set_random_seed(SEED)
start = time.monotonic()

# (validation freeze, final fit freeze); history includes the freeze timestamp.
CUTS = {
    'hm': ('2020-09-07', '2020-09-14'),
    'f1': ('2005-01-01', '2010-01-01'),
    'amazon': ('2015-10-01', '2016-01-01'),
    'stack': ('2020-10-01', '2021-01-01'),
    'event': ('2012-11-21', '2012-11-29'),
    'avito': ('2015-05-08', '2015-05-14'),
    'trial': ('2020-01-01', '2021-01-01'),
}


def log(*msg):
    print(f'[{time.monotonic()-start:6.1f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576:.1f}GiB]',
          *msg, flush=True)


class Data:
    def __init__(self, dataset):
        self.name = 'rel-' + dataset
        self.root = Path('/input/relbench') / self.name
        self.cut = pd.Timestamp(CUTS[dataset][not VAL])
        self.query_dir = Path('/input/queries') / self.name
        self.dest = Path('/work/validation' if VAL else '/work/predictions') / self.name
        self.dest.mkdir(parents=True, exist_ok=True)
        log(self.name, self.cut)

    def file(self, name):
        return self.root / 'db' / (name + '.parquet')

    def db(self, name, cols=None, time=None):
        return pd.read_parquet(self.file(name), columns=cols,
                               filters=[(time, '<=', self.cut)] if time else None)

    def scan(self, name, time=None):
        ds = pl.scan_parquet(self.file(name))
        return ds.filter(pl.col(time) <= self.cut) if time else ds

    def labels(self, task, split):
        return pd.read_parquet(self.root / 'tasks' / task / (split + '.parquet'))

    def train(self, task):
        tr = self.labels(task, 'train')
        if VAL:
            return tr
        return pd.concat([tr, self.labels(task, 'val')], ignore_index=True)

    def query(self, task):
        if VAL:
            return self.labels(task, 'val').iloc[:, :-1].copy()
        return pd.read_parquet(self.query_dir / (task + '.parquet')).reset_index(drop=True)

    def output(self, task, pred, reg=False):
        pred = np.asarray(pred, dtype='float64').ravel()
        assert len(pred) == len(self.query(task)) and np.isfinite(pred).all(), task
        if not reg:
            pred = pred.clip(0, 1)
        np.save(self.dest / (task + '.npy'), pred)
        msg = ''
        if VAL:
            y = self.labels(task, 'val').iloc[:, -1].to_numpy(dtype=float)
            msg = f'val: {(mae if reg else auc)(y,pred):.8f}'
        log('output', task, len(pred), msg)


def to_np(x):
    if isinstance(x, pl.DataFrame):
        return x.cast(pl.Float32).to_numpy()
    return np.asarray(x, dtype='float32')


def report(model, names, n=18):
    if not VAL:
        return
    im = model.feature_importances_
    ix = np.argsort(-im)[:n]
    print('gain:', ' '.join(f'{names[i]}:{im[i]:.2f}' for i in ix))


def cat(x, y, z, reg=False, weight=None, seed=0, show=False, **kw):
    import catboost as cb
    params = dict(iterations=350, learning_rate=.07, depth=7, l2_leaf_reg=4,
                  verbose=False, allow_writing_files=False, thread_count=10,
                  random_seed=SEED + seed)
    if reg:
        params['loss_function'] = 'MAE'
    params.update(kw)
    model = (cb.CatBoostRegressor if reg else cb.CatBoostClassifier)(**params)
    model.fit(to_np(x), y, sample_weight=weight)
    if show:
        report(model, list(x.columns))
    return model.predict(to_np(z)) if reg else model.predict_proba(to_np(z))[:, 1]


def lgb(x, y, z, reg=False, weight=None, seed=0, show=False, **kw):
    import lightgbm as lg
    params = dict(objective='mae' if reg else 'binary', n_estimators=300,
                  learning_rate=.055, num_leaves=31, min_child_samples=80,
                  colsample_bytree=.78, subsample=.85, subsample_freq=1,
                  reg_lambda=2., max_bin=127, n_jobs=10, verbosity=-1,
                  random_state=SEED + seed, importance_type='gain')
    params.update(kw)
    model = lg.LGBMRegressor(**params)
    model.fit(to_np(x), y, sample_weight=weight)
    if show:
        report(model, list(x.columns))
    return model.booster_.predict(to_np(z), num_threads=10)


def xgb(x, y, z, reg=False, weight=None, seed=0, show=False,
        num_round=260, rounds_out=None, **kw):
    import xgboost as xg
    params = dict(objective='reg:absoluteerror' if reg else 'binary:logistic',
                  max_depth=7, eta=.07, min_child_weight=40, max_bin=128,
                  colsample_bytree=.78, subsample=.86, reg_lambda=4.,
                  nthread=10, seed=seed + SEED, tree_method='hist', device='cuda')
    params.update(kw)
    # XGBoost hist; pass a fixed column order. No validation/test examples
    # participate in quantile cuts.
    data = xg.QuantileDMatrix(to_np(x), label=np.asarray(y, dtype=np.float32),
                             weight=weight, max_bin=params['max_bin'], nthread=10)
    model = xg.train(params, data, num_boost_round=num_round)
    del data
    model.set_param({'device': 'cpu', 'nthread': 10})
    if show and VAL:
        gain = model.get_score(importance_type='total_gain')
        names = list(x.columns)
        top = sorted(gain, key=gain.get, reverse=True)[:20]
        print('xgb gain', ' '.join('%s:%.1f' % (names[int(k[1:])], gain[k]*100/sum(gain.values())) for k in top))
    m = to_np(z)
    if rounds_out:
        return [model.inplace_predict(m, iteration_range=(0, i)) for i in rounds_out]
    return model.inplace_predict(m)
