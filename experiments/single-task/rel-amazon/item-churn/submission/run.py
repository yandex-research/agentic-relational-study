"""Offline entry point: python /input/submission/run.py"""
import argparse
import os
import time
from pathlib import Path

for k, v in {'OPENBLAS_NUM_THREADS':2, 'MKL_NUM_THREADS':4, 'OMP_NUM_THREADS':10, 'POLARS_MAX_THREADS':10}.items():
    os.environ[k] = str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', action='store_true',
        help='Use 2015-10-01 as a mock test date, then report AUROC')
    args = parser.parse_args()
    os.environ.setdefault('CHURN_CACHE', '/work/churn_validation' if args.validation else '/work/churn_evaluation')
    import numpy as np
    import polars as pl
    from data import VAL, TEST, to_day, log, task_table
    from build import build_dataset
    from trainer import calendar, selected_days, train
    start = time.monotonic()
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    np.random.seed(seed)
    end = to_day(VAL if args.validation else TEST)
    dates = calendar(end - 91 if args.validation else to_day(VAL))
    build_dataset(end, selected_days(dates))
    # No query data enters preprocessing, training, normalization or even scoring.
    probabilities = train(end, dates, seed, diagnostics=args.validation)
    log('Catalogue scored, seconds elapsed', round(time.monotonic() - start, 1))
    if args.validation:
        from sklearn.metrics import roc_auc_score
        val = task_table('val')
        log('Validation AUROC:', roc_auc_score(val['y'].to_numpy(), probabilities[val['p'].to_numpy()]))
    else:
        ids = pl.read_parquet('/input/queries/rel-amazon/item-churn.parquet',
            columns=['product_id'])['product_id'].to_numpy()
        dest = Path('/work/predictions/rel-amazon/item-churn.npy')
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, probabilities[ids])

if __name__ == '__main__':
    main()
