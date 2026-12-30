"""Offline entry point for rel-event/user-ignore."""
import os
import random
from pathlib import Path

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '2'

import numpy as np
import pandas as pd

from history import History, TEST
from model import scores

QUERIES = Path('/input/queries/rel-event/user-ignore.parquet')
PREDICTIONS = Path('/work/predictions/rel-event/user-ignore.npy')


def main():
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    np.random.seed(seed)
    random.seed(seed)
    db = History(TEST)
    probabilities = scores(db, TEST)
    assert probabilities.shape == (len(db.users),)
    assert np.isfinite(probabilities).all()
    # Only use the masked queries to look up precomputed scores.
    users = pd.read_parquet(QUERIES, columns=['user']).user.to_numpy(dtype=np.int64)
    assert ((users >= 0) & (users < len(probabilities))).all()
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    np.save(PREDICTIONS, probabilities[users])


if __name__ == '__main__':
    main()
