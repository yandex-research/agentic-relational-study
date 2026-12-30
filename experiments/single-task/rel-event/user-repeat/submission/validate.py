"""Optional offline reproduction of the final AUROCs (no masked queries)."""
import argparse
import run  # also sets thread limits before the numerical imports

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from db import CUTOFF, DAY, ROOT, VAL_TIME, historical_examples, load
from model import estimate


def auroc(y, pred):
    is_pos = np.asarray(y) == 1
    n = is_pos.sum()
    return (rankdata(pred)[is_pos].sum() - n*(n+1)/2) / (n*(len(y)-n))


def evaluate(db, dt):
    assert dt+7*DAY <= CUTOFF
    # No task labels enter the rank score. A positive-slope Platt transform
    # is immaterial for AUC, so use raw scores in the rolling comparison.
    table = estimate(db.as_of(dt), dt)
    examples = historical_examples(db, dt)
    v = examples.join(table, on='user')
    assert v.score.notna().all() and v.eligible.all()
    return dict(date=dt, n=len(v), rate=auroc(v.target, v.positive_rate),
                history=auroc(v.target, v.history), full=auroc(v.target, v.score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--daily', action='store_true', help='also score overlapping daily splits')
    args = parser.parse_args()
    db = load()

    # Smoke-test the actual inference and calibration pipeline at val time.
    pred = run.predict_population(db, VAL_TIME)
    val = pd.read_parquet(ROOT / 'tasks/user-repeat/val.parquet')
    q = val[['timestamp', 'user']]
    y_hat = run.lookup(pred, q, VAL_TIME)
    assert y_hat.shape == (len(q),) and np.isfinite(y_hat).all()
    assert np.all((0 <= y_hat) & (y_hat <= 1))
    subset = np.random.default_rng(run.SEED).integers(len(q), size=64)
    assert np.array_equal(run.lookup(pred, q.iloc[subset], VAL_TIME), y_hat[subset])
    check = historical_examples(db, VAL_TIME)
    assert len(check) == len(val) == len(check.merge(val, on=['timestamp', 'user', 'target']))
    print(f'Official validation (n={len(q)}): AUROC {auroc(val.target, y_hat):.6f}')

    days = range(70, 6, -1 if args.daily else -7)
    frame = pd.DataFrame([evaluate(db, CUTOFF-d*DAY) for d in days]).set_index('date')
    weekly = frame[frame.index.weekday == CUTOFF.weekday()]
    print(weekly.round(5).to_string())
    for key, f in [('Weekly', weekly), ('Daily', frame)] if args.daily else [('Weekly', weekly)]:
        cols = ['rate', 'history', 'full']
        results = np.average(f[cols], weights=f.n, axis=0)
        print(f'{key} size-weighted mean AUROC, {len(f)} splits: {dict(zip(cols, results.round(6).tolist()))}')


if __name__ == '__main__':
    main()
