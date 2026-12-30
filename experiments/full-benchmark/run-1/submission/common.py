import os, time, gc, sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score, mean_absolute_error

start = time.time()
seed = int(os.getenv('EVALUATION_SEED', '0'))
np.random.seed(seed)
VALID = os.getenv('RB_VALIDATE', '0') == '1'
NTHREAD = 10
DATA = Path('/input/relbench')
WORK = Path('/work')
DATES = {'amazon': ('2015-10-01', '2016-01-01'), 'avito': ('2015-05-08', '2015-05-14'),
    'event': ('2012-11-21', '2012-11-29'), 'trial': ('2020-01-01', '2021-01-01'),
    'f1': ('2005-01-01', '2010-01-01'), 'hm': ('2020-09-07', '2020-09-14'),
    'stack': ('2020-10-01', '2021-01-01')}


def log(*args):
    print('%.1fs' % (time.time() - start), *args, flush=True)


def score(pred, y, cl=True):
    return (roc_auc_score if cl else mean_absolute_error)(np.asarray(y).astype(float), np.asarray(pred).reshape(-1))


class Bench:

    def __init__(self, ds):
        self.ds = 'rel-' + ds
        self.root = DATA / self.ds
        self.db = self.root / 'db'
        self.cut = pd.Timestamp(DATES[ds][0 if VALID else 1])

    def read(self, t, cols=None, timecol=None):
        return pd.read_parquet(self.db / (t + '.parquet'), columns=cols,
            filters=[(timecol, '<=', self.cut)] if timecol else None)

    def scan(self, t, timecol=None):
        b = pl.scan_parquet(self.db / (t + '.parquet'))
        if timecol:
            b = b.filter(pl.col(timecol) <= self.cut.to_pydatetime())
        return b

    def train(self, task):
        return pd.concat([pd.read_parquet(self.root / 'tasks' / task / (split + '.parquet')) for split in (['train'] if VALID else ['train', 'val'])], ignore_index=True)

    def query(self, task):
        if VALID:
            return pd.read_parquet(self.root / 'tasks' / task / 'val.parquet').iloc[:, :-1].copy()
        return pd.read_parquet(Path('/input/queries') / self.ds / (task + '.parquet'))

    def val(self, task):
        assert VALID
        return pd.read_parquet(self.root / 'tasks' / task / 'val.parquet').iloc[:, -1].to_numpy(dtype=float)

    def put(self, task, pred, cl=True):
        p = np.asarray(pred, dtype='float64').ravel()
        assert len(p) == len(self.query(task)) and np.isfinite(p).all(), task
        if cl:
            p = np.clip(p, 0, 1)
        folder = WORK / ('validation' if VALID else 'predictions') / self.ds
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / (task + '.npy'), p)
        if VALID:
            log('validation:', self.ds, task, '%.8f' % score(p, self.val(task), cl), 'mean', p.mean())
        else:
            log('wrote', self.ds, task)


def clean(x):
    return np.nan_to_num(np.asarray(x, dtype='float32'), nan=-1., posinf=-1., neginf=-1.)


def cat(x, y, z, it=400, depth=6, lr=.05, loss='Logloss', rs=0, wt=None, imp=False, gpu=False, **kw):
    import catboost as cb
    params = dict(iterations=it, depth=depth, learning_rate=lr, loss_function=loss, random_seed=rs + seed,
        thread_count=NTHREAD, allow_writing_files=False, verbose=False, task_type='GPU' if gpu else 'CPU')
    params.update(kw)
    c = loss in ['Logloss', 'CrossEntropy', 'MultiClass']
    m = (cb.CatBoostClassifier if c else cb.CatBoostRegressor)(**params)
    m.fit(x, y, sample_weight=wt)
    if imp and VALID:
        log('importance',
            sorted(zip(getattr(x, 'columns', range(x.shape[1])), m.feature_importances_.round(3)),
            key=lambda a: -a[1])[:int(imp)])
    if c:
        p = m.predict_proba(z, thread_count=NTHREAD)
        return p if loss == 'MultiClass' else p[:, 1]
    return m.predict(z, thread_count=NTHREAD)


def light(x, y, z, it=200, leaves=31, lr=.05, loss='binary', rs=0, wt=None, imp=False, **kw):
    import lightgbm as lgb
    params = dict(objective=loss, num_leaves=leaves, num_threads=NTHREAD, verbosity=-1, learning_rate=lr,
        seed=seed + rs, force_col_wise=True, deterministic=True)
    params.update(kw)
    train = lgb.Dataset(x, label=np.asarray(y, dtype='float32'), weight=wt)
    model = lgb.train(params, train, num_boost_round=it)
    if imp and VALID:
        log('gain',
            sorted(zip(getattr(x, 'columns', range(x.shape[1])), model.feature_importance('gain').round(3)),
            key=lambda a: -a[1])[:int(imp)])
    return model.predict(z, num_threads=NTHREAD)


def pfn(x, y, z, cl=True, rs=0, est=3, out='median', batch=2048):
    """Use local TabPFN with train-only preprocessing, no grouping, no fingerprints.

    Train-only context; the KV cache fixes that context before prediction.
    No transductive preprocessing or test-to-test attention. Use identical
    block sizes (padding from training data) even for a single request.
    Host backing and smaller blocks are available for memory pressure.
    """
    import torch
    from tabpfn.errors import TabPFNOutOfMemoryError
    small = batch <= 512 or torch.cuda.mem_get_info()[0] < 28 * (1 << 30)
    for retry in (False, True):
        torch.cuda.empty_cache()
        size = min(256, batch) if retry else (min(512, batch) if small else batch)
        try:
            return _pfn(x, y, z, cl, rs, est, out, size, small or retry)
        except (torch.OutOfMemoryError, TabPFNOutOfMemoryError):
            if retry:
                raise
            log('Retrying with host cache and smaller chunks')
        finally:
            gc.collect()
            torch.cuda.empty_cache()


def _pfn(x, y, z, cl, rs, est, out, batch, offload):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    import torch
    m = (TabPFNClassifier if cl else TabPFNRegressor)(n_estimators=est,
        model_path='/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors', device='cuda',
        ignore_pretraining_limits=True, inference_config={'FINGERPRINT_FEATURE': False}, random_state=seed + rs,
        fit_mode='fit_with_cache', n_preprocessing_jobs=2, keep_cache_on_device=not offload,
        kv_cache_on_host=True if offload else None)
    x = np.asarray(x, dtype='float32')
    z = np.asarray(z, dtype='float32')
    y = np.asarray(y, dtype='float32')
    m.fit(x, y)
    p = []
    for i in range(0, len(z), batch):
        part = np.ascontiguousarray(z[i:i + batch])
        n = len(part)
        if n < batch:
            part = np.concatenate([part, x[:batch - n]], axis=0)
        if cl:
            p.append(m.predict_proba(part)[:n, 1])
        else:
            p.append(m.predict(part, output_type=out)[:n])
    return np.concatenate(p)


def xgb_models(x, y, z, configs, wt=None, curve=None, cols=None, bins=128, imp=0):
    """Histogram boosted trees. Build common quantization only from the training set."""
    import xgboost as xgb
    d = xgb.QuantileDMatrix(x, label=y, weight=wt, max_bin=bins, nthread=NTHREAD)
    hold = xgb.DMatrix(z, nthread=NTHREAD)
    log('made bins', x.shape)
    preds = []
    for i, config in enumerate(configs):
        params = dict(objective='binary:logistic', max_depth=7, learning_rate=.07, subsample=.78,
            colsample_bytree=.7, colsample_bylevel=.8, device='cuda', tree_method='hist', min_child_weight=10,
            reg_lambda=4., max_bin=bins, nthread=NTHREAD, seed=seed + i)
        params.update(config)
        n = params.pop('it', 250)
        m = xgb.train(params, d, num_boost_round=n)
        if imp and VALID:
            gain = m.get_score(importance_type='total_gain')
            log('gain',
                [(cols[int(k[1:])] if cols is not None and k[1:].isdigit() and k.startswith('f') else k,
                round(v, 1)) for k, v in sorted(gain.items(), key=lambda a: -a[1])[:imp]])
        if curve is not None and VALID:
            for k in [n // 4, n // 2, n * 3 // 4, n]:
                curve(str(i) + ':' + str(k), m.predict(hold, iteration_range=(0, k)))
        preds.append(m.predict(hold))
        log('xgb done', i)
    return preds
