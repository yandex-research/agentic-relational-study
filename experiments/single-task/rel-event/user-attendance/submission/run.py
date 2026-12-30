"""Run from scratch: python /input/submission/run.py"""
import os
from pathlib import Path

# Small dense Newton systems. A single BLAS thread is sufficient and avoids
# oversubscribing the host during the repeated fits.
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd

from attendance import FrozenDB, TEST
from model import predict

QUERY_FILE = Path('/input/queries/rel-event/user-attendance.parquet')
OUTPUT_FILE = Path('/work/predictions/rel-event/user-attendance.npy')
SEED = int(os.environ.get('EVALUATION_SEED', '0'))


def score_users(cutoff):
    np.random.seed(SEED)  # all fits and augmentation are deterministic
    db = FrozenDB(cutoff)
    train = db.training()
    print(f'{cutoff.date()}: {len(train)} training rows at {train.days_ago.nunique()} origins', flush=True)
    return predict(train, db.features(cutoff))


def lookup(scores, user):
    ids = user.to_numpy(dtype=np.int64, na_value=-1)
    valid = (ids >= 0) & (ids < len(scores))
    out = np.zeros(len(ids), dtype=np.float64)
    out[valid] = scores[ids[valid]]
    return out


def main():
    # Finish the predictions on the users table before reading any queries.
    scores = score_users(TEST)
    user = pd.read_parquet(QUERY_FILE, columns=['user'])['user']
    out = lookup(scores, user)
    assert out.shape == (len(user),) and np.isfinite(out).all()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_FILE, out, allow_pickle=False)


if __name__ == '__main__':
    main()
