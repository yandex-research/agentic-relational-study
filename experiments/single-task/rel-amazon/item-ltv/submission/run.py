"""Offline entry point. The default mode needs only the supplied database and queries."""
import os
os.environ['POLARS_MAX_THREADS'] = '10'
os.environ['OMP_NUM_THREADS'] = '10'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import argparse
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
from data import DB, TEST, VAL, CACHE, date
from prepare import prepare, Splits
from forecast import forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true', help='Use the RelBench validation origin and report MAE')
    parser.add_argument('--quarters-back', type=int, default=0, choices=range(4),
                        help='With --validate, move the validation origin back this many 91-day windows')
    parser.add_argument('--fast', action='store_true', help='Run a smaller smoke-test configuration')
    args = parser.parse_args()
    if args.quarters_back and not args.validate:
        parser.error('--quarters-back requires --validate')
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    random.seed(seed)
    np.random.seed(seed)
    start = time.monotonic()
    split = Splits(VAL - 91 * args.quarters_back if args.validate else TEST, fast=args.fast)
    prepare(split)
    save = CACHE / f'val_{split.origin}.npz' if args.validate else None
    counts = forecast(split, seed=seed, debug_path=save)
    # No query data was involved in feature computation, training, or even
    # model inference. This is simply an indexing operation in query order.
    prices = pd.read_parquet(DB/'db/product.parquet', columns=['product_id', 'price']).set_index('product_id')['price']
    forecasts = prices.reindex(np.arange(len(counts))).to_numpy(dtype=np.float64)*counts
    assert np.isfinite(forecasts).all()
    print(f'Finished catalog in {(time.monotonic()-start)/60:.2f} minutes', flush=True)
    if args.validate:
        assert split.origin + 91 <= TEST
        name = 'train' if args.quarters_back else 'val'
        queries = pd.read_parquet(DB/f'tasks/item-ltv/{name}.parquet')
        queries = queries[queries.timestamp == pd.Timestamp(date(split.origin))]
        assert len(queries) > 0
        pred = forecasts[queries.product_id.to_numpy(dtype=np.int64)]
        print(f'Validation MAE: {np.mean(abs(pred-queries.ltv.to_numpy())):.6f}')
    else:
        queries = pd.read_parquet('/input/queries/rel-amazon/item-ltv.parquet', columns=['product_id'])
        pred = forecasts[queries.product_id.to_numpy(dtype=np.int64)]
        dest = Path('/work/predictions/rel-amazon/item-ltv.npy')
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, pred)

if __name__ == '__main__':
    main()
