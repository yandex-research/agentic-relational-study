"""Offline entry point: rel-amazon/user-ltv."""
import os
os.environ['POLARS_MAX_THREADS']='12'
os.environ['OMP_NUM_THREADS']='12'

import argparse
import gc
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from preprocess import TASK, TEST, VAL, prepare
from tables import Database, COLUMNS, DAY, training_dates, load
from learner import Examples, amount, configure, run_nn
from model import Fusion, Context, Split, MultiView, Profiles, inputs

QUERY = Path('/input/queries/rel-amazon/user-ltv.parquet')
OUTPUT = Path('/work/predictions/rel-amazon/user-ltv.npy')

# (model, loss, profile channels, seed offset, dropout probability)
ENSEMBLES = [
    [(Context, 'cond', 32, 4, .30), (Split, 'mass', 48, 5, .30),
     (Fusion, 'mass', 32, 6, .30)],
    [(Context, 'cond', 48, 0, .30), (MultiView, 'ordinal', 48, 1, .30),
     (Split, 'mass', 32, 2, .30)],
]


def schedules(cutoff):
    # Offset the sampling grids to diversify the time periods captured during
    # training. Include the most recent fully observed label window as well.
    dates = training_dates(cutoff)
    return [dates, [d-11*DAY for d in dates] + [cutoff-91*DAY]]


def fit_predict(folder, dates, x, bands, members, seed=0, epochs=5, callback=None):
    """Train one sub-ensemble. Only the training tables are used to fit scalers."""
    configure(seed)
    train = [(load(folder,d,'x'),load(folder,d,'y')) for d in dates]
    data = Examples(train,x,COLUMNS)
    torch.cuda.empty_cache()
    data.aux = Profiles([load(folder,d,'bands') for d in dates], bands)
    torch.cuda.empty_cache()
    curves = []
    for i, (network, loss, ch, offset, drop) in enumerate(members):
        print('fitting',network.__name__,ch,'channels',flush=True)
        construct = partial(network,channels=ch,**inputs(COLUMNS))
        p = run_nn(data,epochs=epochs,batch=8192,lr=.003,seed=seed+offset,drop=drop,
                   construct=construct,kind=loss,weight=.45)
        curves.append(p)
        if callback:
            callback(i,p,data.vscale)
    return torch.stack(curves).mean(0), data.vscale


def predict_amount(curve,scale,x):
    # The return probability and tails were a little optimistic on recent
    # forward splits. Use a mild quantile correction; shrink the correction
    # for the most active users and long-form reviewers.
    def col(k):
        return torch.tensor(x[:,COLUMNS.index(k)],device=curve.device)
    length = col('loglen_91')
    brief = ((5.4-length)/1.6).clip(0,1)
    long = ((length-5)/1.8).clip(0,1)
    active = ((curve[:,0]-.67)/.28).clip(0,1)
    adjustment = .034 + .015*brief - .017*long - .016*active
    # Monotone rearrangement of the small deviations in the ordinal models.
    p = curve.sort(dim=1,descending=True).values
    return amount(p,scale,q=.5-adjustment)


def run(folder, seed, validation=False, smoke=False):
    cutoff = VAL if validation else TEST
    configure(seed)
    prepare(cutoff,folder)
    db = Database(folder)
    grids = schedules(cutoff)
    if smoke:
        grids = [grids[0][-2:]]
    mean_curves = []
    for i, dates in enumerate(grids):
        for d in dates:
            if not (folder/f'{d}_y.npy').exists():
                db.train_table(d)
        if i==0:
            # Prediction data enter only here, in the supplied order. All
            # relational features are functions of (D, key, historical DB).
            query = pl.read_parquet(TASK/'val.parquet' if validation else QUERY,
                                    columns=['customer_id'])
            x, bands = db.features(query['customer_id'].to_numpy(),cutoff)
        members = ENSEMBLES[i] if not smoke else ENSEMBLES[i][:1]
        pred, scale = fit_predict(folder,dates,x,bands,members,seed=seed,
                                  epochs=1 if smoke else 5)
        mean_curves.append(pred)
        gc.collect()
        torch.cuda.empty_cache()
        # Only keep files still required by another training grid.
        for d in dates:
            if not any(d in g for g in grids[i+1:]):
                for kind in ('x','y','bands'):
                    (folder/f'{d}_{kind}.npy').unlink()
    curve = torch.stack(mean_curves).mean(0)
    preds = predict_amount(curve,scale,x).cpu().numpy()
    assert preds.shape==(len(query),) and np.isfinite(preds).all()
    if validation:
        truth = pl.read_parquet(TASK/'val.parquet',columns=['ltv'])['ltv'].to_numpy()
        raw = amount(curve,scale).cpu().numpy()
        print(f'Validation MAE: raw {np.abs(truth-raw).mean():.6f}  final {np.abs(truth-preds).mean():.6f}')
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate',action='store_true',help='Use 2015-10-01 instead of the test cutoff.')
    parser.add_argument('--smoke',action='store_true',help='Shortened end-to-end check on validation.')
    args = parser.parse_args()
    seed = int(os.environ.get('EVALUATION_SEED','0'))
    start = time.time()
    validation = args.validate or args.smoke
    with TemporaryDirectory(prefix='ltv_',dir='/work') as folder:
        preds = run(Path(folder),seed,validation=validation,smoke=args.smoke)
    print('Finished in %.1f seconds'%(time.time()-start),flush=True)
    if not validation:
        OUTPUT.parent.mkdir(parents=True,exist_ok=True)
        np.save(OUTPUT,preds)


if __name__=='__main__':
    main()
