"""Offline entry point. With --validate DATE run an historical backtest instead."""
import os
import time
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
from data import TEST,VAL,TASK,day,HORIZON
from pipeline import Store
from models import predict


def submit(probabilities):
    # Everything, including fitting all preprocessing, is already finished.
    # Only a point lookup depends on the query, not the other queries.
    queries=pd.read_parquet('/input/queries/rel-stack/user-badge.parquet',columns=['UserId'])
    out=probabilities[queries.UserId.to_numpy(dtype=np.int64)]
    assert np.isfinite(out).all() and out.ndim==1
    dest=Path('/work/predictions/rel-stack/user-badge.npy')
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.save(dest,out)


def validate(cutoff,probabilities):
    from datetime import date, timedelta
    from features import labels
    from data import Database
    from sklearn.metrics import roc_auc_score,log_loss
    raw=pd.read_parquet(TASK/('val.parquet' if cutoff==VAL else 'train.parquet'))
    raw=raw.loc[raw.timestamp==pd.Timestamp(cutoff)]
    if len(raw):
        p=probabilities[raw.UserId.to_numpy(dtype=np.int64)]
        print('RelBench AUROC',roc_auc_score(raw.WillGetBadge,p))
    # Retrieve ground truth for diagnostics only, after prediction.
    through=(date.fromisoformat(cutoff)+timedelta(days=HORIZON)).isoformat()
    y=labels(Database(through),cutoff)
    print('All badges AUROC',roc_auc_score(y.raw,probabilities))
    print('Excluding irregular/discontinued awards AUROC',roc_auc_score(y['all'],probabilities),
          'Log loss',log_loss(y['all'],probabilities))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validate',default=None,metavar='YYYY-MM-DD')
    args=parser.parse_args()
    if args.validate:
        assert day(args.validate)+HORIZON<=day(TEST)
    start=time.monotonic()
    seed=int(os.environ.get('EVALUATION_SEED','0'))
    random.seed(seed);np.random.seed(seed)
    cutoff=args.validate or TEST
    store=Store(cutoff).prepare()
    p=predict(store,seed)
    print('Total prediction time %.1fs' % (time.monotonic()-start),flush=True)
    if args.validate:
        validate(cutoff,p)
    else:
        submit(p)


if __name__=='__main__':main()
