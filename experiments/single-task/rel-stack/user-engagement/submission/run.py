"""Offline entry point. Use --validate YYYY-MM-DD to backtest on a supplied date."""
import argparse
import gc
import os
import random
import time
from pathlib import Path

os.environ['POLARS_MAX_THREADS'] = '10'
os.environ['OMP_NUM_THREADS'] = '10'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score, log_loss

import content
import details
import horizon
import interests
import models
import supplement
from database import Database, TEST, VAL, days, examples
from features import Features

OUT = Path('/work/predictions/rel-stack/user-engagement.npy')
START = time.monotonic()


def log(*msg):
    print(f'[{time.monotonic() - START:7.1f}s]', *msg, flush=True)


def feature_table(rows, db):
    f = Features(rows)
    return f.make(rows, db, more=(content.content, interests.interest_features,
                                  supplement.extra, details.details))


def prepare(cutoff, validation, seed):
    log('Reading database through', cutoff)
    db = Database(cutoff)
    train, query = examples(db, cutoff, validation)
    log('Fitting auxiliary text models on the dated database')
    content.prepare_text(db, seed)
    interests.prepare(db, seed)

    log('Computing train features')
    # Within-user order makes the range lookups much faster. Use a fixed
    # chronological order for all model training, independent of file order.
    train = feature_table(train.sort_values(['OwnerUserId', 'timestamp']), db).sort(['date', 'uid'])
    log('Train shape', train.shape)
    targets = horizon.labels(train['uid'].to_numpy(), train['date'].to_numpy(), db)
    # Check event type, inclusions of endpoints, and correct label alignment.
    assert np.array_equal(targets[0][:, 0], train['target'].to_numpy())

    log('Computing query features')
    # Preserve query order. Each row makes its own lookups into the database.
    masked = query[['timestamp', 'OwnerUserId']].assign(contribution=np.nan)
    features = feature_table(masked, db)
    assert features.columns == train.columns
    assert np.array_equal(features['uid'].to_numpy(), query.OwnerUserId.to_numpy())
    labels = query.contribution.to_numpy() if validation else None
    return train, features, targets, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', nargs='?', const=VAL,
                        help='Backtest instead of reading the evaluator query file.')
    args = parser.parse_args()
    validation = args.validate is not None
    cutoff = args.validate if validation else TEST
    if validation and days(cutoff) + 91 > days(TEST):
        raise ValueError('Validation window extends beyond the test cutoff')
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    train, queries, targets, labels = prepare(cutoff, validation, seed)
    gc.collect()
    scores = models.ensemble(train, queries, targets, seed, log)
    proba = expit(scores + models.retention_prior(queries))
    assert proba.shape == (len(queries),) and np.isfinite(proba).all()
    if validation:
        log('Before prior adjustment', roc_auc_score(labels, scores))
        log('Backtest', cutoff, 'AUROC', roc_auc_score(labels, proba), 'log loss', log_loss(labels, proba))
    else:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        np.save(OUT, proba, allow_pickle=False)
        log('Saved', OUT)


if __name__ == '__main__':
    main()
