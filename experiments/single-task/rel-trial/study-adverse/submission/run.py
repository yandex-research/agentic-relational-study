"""Offline entry point for rel-trial/study-adverse. No development artifacts required."""
import os
import time
import random
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = '/input/models/hub'
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ.setdefault('TRITON_CACHE_DIR', '/work/.cache/triton')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import torch

import adjust
import clinical
import database
import extra
import features
import foundation
import neighbors
import network
import text

SEED = int(os.environ.get('EVALUATION_SEED', '0'))
QUERY = Path('/input/queries/rel-trial/study-adverse.parquet')
OUTPUT = Path('/work/predictions/rel-trial/study-adverse.npy')


def predict(queries, cutoff, seed=SEED, report=None):
    start = time.monotonic()

    def log(msg):
        print(f'{time.monotonic()-start:6.1f}s  {msg}', flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not len(queries):
        return np.empty(0, dtype=np.float64)

    # The first n rows are labeled trials, in deterministic historical order.
    # The remaining rows are ONLY to transform/predict. The order and number
    # of those rows carry no information. We never use a query-dependent fit.
    x, g = database.build(queries, cutoff)
    n = len(g)
    log(f'{n} historical results, {len(x)-n} prediction rows')
    basic = features.basic_features(x)
    base = pd.concat([basic, clinical.priors(x, basic)], axis=1)
    other = extra.extra_signals(x, base)
    aux = extra.auxiliary(g, x, cutoff)
    log('built study and clinical features')

    parts = text.vectorize(x, n)
    log('fit text representations on history')
    ridge = text.ridge_features(parts, g, x.enrollment, seed)
    foundation.release()
    log('cross-fitted ridge scores')
    near = neighbors.neighbors(parts, n)
    knn = neighbors.get_nn_features(x, base, g, near)
    foundation.release()
    log('retrieved related trials')
    history = extra.history_features(x, g, base, parts, aux, near, seed)
    del near
    foundation.release()
    log('computed historical exposure profiles')

    meta = network.make_meta(pd.concat([base, other], axis=1), g, aux, parts, seed)
    del parts
    foundation.release()
    log('cross-fitted text and outcomes network')
    dense = pd.concat([base, ridge, knn], axis=1)
    nn_pred = network.dense_model(dense, g, seed)
    foundation.release()
    torch.backends.cuda.matmul.allow_tf32 = False
    log('trained dense ordinal networks')
    z = pd.concat([dense, other, history, meta], axis=1)
    assert z.index.equals(x.index) and not z.columns.has_duplicates
    assert np.isfinite(z.to_numpy()).all()
    raw = foundation.ensemble(z, g, nn_pred, seed, log)
    q = x.iloc[n:]
    result = adjust.adjusted(q, base.iloc[n:], raw)
    if report is not None:
        report['before_clinical_adjustment'] = pd.Series(raw, index=q.index)
        report['dense'] = pd.Series(nn_pred, index=q.index)
    ans = result.loc[queries.nct_id].to_numpy(dtype=np.float64)
    assert ans.shape == (len(queries),) and np.isfinite(ans).all()
    log('finished')
    return ans


def main():
    q = pd.read_parquet(QUERY, columns=['nct_id','timestamp'])
    pred = predict(q, database.TEST_DATE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT, pred)


if __name__ == '__main__':
    main()
