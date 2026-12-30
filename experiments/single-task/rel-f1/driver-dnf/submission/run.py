"""Entry point for rel-f1/driver-dnf."""
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

from model import Forecaster

TASK = 'rel-f1/driver-dnf'
QUERIES = Path('/input/queries') / (TASK + '.parquet')
OUTPUT = Path('/work/predictions') / (TASK + '.npy')


def run(cutoff, query_path, output_path):
    np.random.seed(int(os.environ.get('EVALUATION_SEED', '0')))
    model = Forecaster(cutoff)
    queries = pd.read_parquet(query_path, columns=['date', 'driverId'])
    p = model.predict(queries)
    assert p.shape == (len(queries),) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, p, allow_pickle=False)


if __name__ == '__main__':
    run(2010, QUERIES, OUTPUT)
