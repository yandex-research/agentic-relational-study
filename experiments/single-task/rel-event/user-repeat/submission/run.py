"""Submission entry point. Run directly; the only output file is predictions."""
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from db import CUTOFF, DAY, load, task_labels
from model import estimate


QUERY_FILE = Path('/input/queries/rel-event/user-repeat.parquet')
OUTPUT_FILE = Path('/work/predictions/rel-event/user-repeat.npy')
SEED = int(os.environ.get('EVALUATION_SEED', '0'))


def calibration(database, through):
    """Regularized Platt scaling of historical, time-forward estimates.

    This is for probability calibration only, not for rank. Use the same
    14-day lookback as at validation time; some multi-date task training rows
    have the last positive more than 14 days ago.
    """
    labels = task_labels(through)
    examples = []
    for t, frame in labels.groupby('timestamp'):
        past = database.as_of(t)
        seen = frame.loc[frame.user.isin(past.users.index)]
        if seen.empty:
            continue
        hist = estimate(past, t)
        pred = seen.merge(hist[hist.eligible][['score']], left_on='user', right_index=True)
        if len(pred):
            examples.append(pred)
    if not examples:
        return np.array([0., 1.])
    fit = pd.concat(examples, ignore_index=True)
    weights = np.exp2(-((through-fit.timestamp)/DAY).to_numpy()/56.)
    X = np.column_stack((np.ones(len(fit)), fit.score))
    y = fit.target.to_numpy()

    def objective(b):
        logits = X @ b
        loss = weights @ (np.logaddexp(logits, 0.)-y*logits)
        grad = X.T @ (weights*(expit(logits)-y))
        diff = b - np.array([0., 1.])
        return loss + 25.*(diff @ diff), grad + 50.*diff

    return minimize(objective, [0., 1.], jac=True, method='L-BFGS-B',
                    bounds=[(-1., 1.), (.4, 2.)]).x


def predict_population(database, through):
    db = database.as_of(through)
    intercept, slope = calibration(db, through)
    scores = estimate(db, through).score
    probabilities = expit(intercept+slope*scores)
    assert np.isfinite(probabilities).all()
    return probabilities


def lookup(probabilities, queries, through):
    """Independent, order-preserving key lookup; also works for repeated IDs."""
    if not pd.to_datetime(queries.timestamp).eq(through).all():
        raise ValueError('Expected the single user-repeat prediction timestamp')
    return probabilities.reindex(queries.user.to_numpy(), fill_value=.5).to_numpy(dtype=np.float64)


def main():
    np.random.seed(SEED)
    scores = predict_population(load(), CUTOFF)
    # Read the masked table only after training, preprocessing and scoring.
    queries = pd.read_parquet(QUERY_FILE)
    predictions = lookup(scores, queries, CUTOFF)
    OUTPUT_FILE.parent.mkdir(exist_ok=True, parents=True)
    np.save(OUTPUT_FILE, predictions)


if __name__ == '__main__':
    main()
