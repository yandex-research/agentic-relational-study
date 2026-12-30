"""Offline entry point for rel-trial/study-outcome. See README.md."""
import os
import time
import argparse
import random
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np
import pandas as pd
import torch
import build
import data
import model

QUERY_FILE = Path('/input/queries/rel-trial/study-outcome.parquet')
OUTPUT_FILE = Path('/work/predictions/rel-trial/study-outcome.npy')


def main(validate=None):
    start = time.monotonic()
    def log(*args):
        print(f'[{time.monotonic()-start:6.1f}s]', *args, flush=True)

    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if validate:
        path = data.TASK / ('val.parquet' if validate == 2020 else 'train.parquet')
        rows = pd.read_parquet(path, columns=['nct_id', 'timestamp'])
        query = rows[rows.timestamp.dt.year == validate]
        through = query.timestamp.iloc[0]
        assert through + data.WINDOW <= data.TTEST
    else:
        through = data.TTEST
        query = pd.read_parquet(QUERY_FILE, columns=['nct_id', 'timestamp'])
    train, targets, test = build.build(through, query, log=log)
    assert np.array_equal(test.index.to_numpy(), query.nct_id.to_numpy())
    log('Training with', len(train), 'labeled examples')
    p = model.predict(train, targets, test, seed, log=log)
    assert p.shape == (len(query),) and np.isfinite(p).all()
    if validate:
        from sklearn.metrics import roc_auc_score
        y = pd.read_parquet(path, columns=['outcome']).loc[query.index, 'outcome']
        log('Validation AUROC:', roc_auc_score(y, p))
        return
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_FILE, p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', type=int, nargs='?', const=2020, choices=range(2014, 2021),
                        help='validate at a historical RelBench origin (default: 2020)')
    main(**vars(parser.parse_args()))
