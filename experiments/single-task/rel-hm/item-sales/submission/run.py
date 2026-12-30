"""Offline entry point for rel-hm / item-sales.

Run without flags for submission. --validate reruns the system at the
RelBench validation cutoff, without reading any query file.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '9'
os.environ['MKL_NUM_THREADS'] = '4'

import argparse
import gc
import random
import time
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

import adjust
import context
import features
import panel
import shop
from cold import Launch
from train import train, training_days


QUERY = Path('/input/queries/rel-hm/item-sales.parquet')
OUTPUT = Path('/work/predictions/rel-hm/item-sales.npy')
VAL = Path('/input/relbench/rel-hm/tasks/item-sales/val.parquet')


def build(t, seed):
    # All preprocessing is on the DB, and stops at t. Caches are local to
    # this invocation, and aligned by increasing internal article key.
    a, panels, price = panel.daily(cutoff=t)
    sn = features.Snapshots(a, panels, price)
    hist = adjust.conditions(a, panels, t)
    season = context.season_group(a)
    launch = Launch(a, sn.first[t], panels[0]['n'] + panels[1]['n'],
                    panels[0]['sale'] + panels[1]['sale'])
    dates = sorted({t}.union(*(training_days(t, k) for k in range(3))), reverse=True)
    features.generate(sn, dates)
    context.build(dates, a, panels)
    del sn, panels, price
    gc.collect()
    shop.build(dates, t)
    print('Estimating launch demand', flush=True)
    return hist, season, launch.fit(t, seed).predict(t)


def forecast(t, seed, validate):
    start = time.monotonic()
    history, season, cold = build(t, seed)
    print('Preprocessing finished after %.1f s' % (time.monotonic() - start), flush=True)
    results = np.zeros(panel.N, dtype=np.float64)
    results[cold[0]] = cold[1]
    log = None
    if validate:
        truth = pd.read_parquet(VAL).sort_values('article_id').sales.to_numpy()
        def log(name, x, hat):
            y = results.copy()
            y[x.item.to_numpy(np.int32)] = hat
            print('Validation MAE (before adjustments): %.8f' % np.mean(abs(y - truth)), flush=True)
    x, prediction = train(t, seed, log)
    ids = x.item.to_numpy(np.int32)
    if validate:
        log('ensemble', x, prediction)
    results[ids] = adjust.postprocess(x, prediction, season, history, t)
    # No recent activity but previously introduced: leave at zero.
    assert np.isfinite(results).all() and np.min(results) >= 0
    print('Finished after %.1f s' % (time.monotonic() - start), flush=True)
    if validate:
        print('Final validation MAE: %.8f' % np.mean(abs(results - truth)), flush=True)
    return results


def write_predictions(pred):
    # Already fitted and predicted across the catalog. Only a lookup depends
    # on the provided query, not any other query, nor its position.
    df = pd.read_parquet(QUERY)
    assert pd.to_datetime(df['timestamp']).eq(panel.TEST).all()
    ids = df['article_id'].to_numpy(dtype=np.int64)
    assert np.all((0 <= ids) & (ids < len(pred)))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT, pred[ids], allow_pickle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cutoff = pd.Timestamp('2020-09-07') if args.validate else panel.TEST
    print('Cutoff', cutoff, 'seed', seed, flush=True)
    here = Path.cwd()
    with tempfile.TemporaryDirectory(dir=here, prefix='hm_') as cache:
        os.chdir(cache)
        try:
            pred = forecast(panel.day(cutoff), seed, args.validate)
        finally:
            os.chdir(here)
    if not args.validate:
        write_predictions(pred)


if __name__ == '__main__':
    main()
