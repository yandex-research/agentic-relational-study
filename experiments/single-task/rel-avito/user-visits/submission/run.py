"""Offline entry point. With no arguments, fit to May 14 and write the submission."""
import os

# Limit native thread pools before importing numpy / torch.
os.environ['OMP_NUM_THREADS'] = '10'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
from pathlib import Path
import random
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd
import torch

from events import CUTOFF, T0, DB, DAY, load
from panel import assemble
from forecast import forecast

TASK = 'rel-avito/user-visits'
QUERY_FILE = Path('/input/queries') / (TASK+'.parquet')
OUTPUT_FILE = Path('/work/predictions') / (TASK+'.npy')


def fit(freeze, horizon, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with tempfile.TemporaryDirectory(prefix='visits-',dir='/work') as work:
        users, log = load(freeze)
        panel = assemble(users,log,freeze,horizon,work)
        del log
        pred = forecast(panel,seed)
    assert pred.shape == (len(users),) and np.isfinite(pred).all()
    return pred


def write_predictions(pred):
    # The input file is only used for a final lookup. We never transform or
    # train on the evaluator's queries, or condition on batch composition.
    ids = pd.read_parquet(QUERY_FILE,columns=['UserID']).UserID.to_numpy(dtype=np.int64)
    assert np.all((ids>=0)&(ids<len(pred)))
    OUTPUT_FILE.parent.mkdir(parents=True,exist_ok=True)
    np.save(OUTPUT_FILE,pred[ids],allow_pickle=False)


def validate(pred, freeze, h):
    from sklearn.metrics import roc_auc_score
    if freeze==13 and h==4:
        table = pd.read_parquet(DB.parent/'tasks/user-visits/val.parquet')
    else:
        # Evaluation only; features and models were already frozen and scored.
        con=duckdb.connect(config={'threads':8})
        table=con.sql(f"""
            SELECT UserID, COUNT(DISTINCT AdID)>1 AS num_click
            FROM '{DB}/VisitStream.parquet'
            WHERE UserID IS NOT NULL AND date_diff('second',date '{T0}',ViewDate)
                  BETWEEN {freeze*DAY+1} AND {(freeze+h)*DAY}
            GROUP BY UserID
        """).df()
        con.close()
    scores = pred[table.UserID.to_numpy(dtype=np.int64)]
    auc = roc_auc_score(table.num_click,scores)
    print(f'Frozen day {freeze} horizon {h} N={len(scores)} validation AUROC={auc:.7f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate',type=int,metavar='DAY',
                        help='history length for validation, e.g. 13 = May 8')
    parser.add_argument('--horizon',type=int,choices=(1,2,4),default=4)
    args=parser.parse_args()
    start=time.monotonic()
    seed=int(os.environ.get('EVALUATION_SEED','0'))
    if args.validate is None:
        if args.horizon!=4:
            parser.error('Only --validate accepts shorter prediction windows')
        pred=fit(CUTOFF,4,seed)
        write_predictions(pred)
    else:
        if not (10<=args.validate<=CUTOFF-args.horizon):
            parser.error('Invalid validation range')
        pred=fit(args.validate,args.horizon,seed)
        validate(pred,args.validate,args.horizon)
    print('Elapsed seconds:',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
