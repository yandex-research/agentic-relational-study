"""Optional evaluation of the submitted system on known labels only."""
import argparse
from run import score_users, lookup

import numpy as np
import pandas as pd
from attendance import WEEK, ROOT, VAL, TEST, FrozenDB


def evaluate(cutoff, scores, truth):
    if cutoff == VAL:
        y = pd.read_parquet(ROOT / 'tasks/user-attendance/val.parquet')
    else:
        # Only for the metric; never passed to score_users. Keep users whose
        # profiles were already available at the start of this split.
        assert cutoff + WEEK <= TEST
        labels = truth.labels(cutoff)
        labels = labels[labels.index < len(scores)]
        y = pd.DataFrame({'user': labels.index, 'target': labels['sum'].to_numpy()})
    pred = lookup(scores, y.user)
    target = y.target.to_numpy()
    err = np.abs(pred - target)
    print(f'{cutoff.date()}: n={len(y)}, zero={target.mean():.6f}, MAE={err.mean():.6f}', flush=True)
    return len(err), err.sum(), target.sum()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rolling', action='store_true', help='35 daily validation origins')
    args = parser.parse_args()
    dates = pd.date_range(end=TEST - WEEK, periods=35, freq='D') if args.rolling else [VAL]
    # No feature or training-label computation shares state across splits.
    results = [(d, score_users(d)) for d in dates]
    truth = FrozenDB(TEST) if args.rolling else None
    n, err, zero = np.sum([evaluate(d, s, truth) for d, s in results], axis=0)
    print(f'Pooled n={int(n)}, zero={zero/n:.6f}, MAE={err/n:.6f}')
