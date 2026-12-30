"""Train from scratch and write predictions for rel-avito/ad-ctr."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='8'
os.environ['POLARS_MAX_THREADS']='9'
os.environ['TABPFN_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_OFFLINE']='1'

import argparse
import random
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch

from data import START, TEST_DAY, load_ads, load_events, future
from features import build
from learners import catboost_predict, tabpfn_predict
import network

SEED=int(os.environ.get('EVALUATION_SEED','0'))
TASK=Path('/input/relbench/rel-avito/tasks/ad-ctr')
QUERIES=Path('/input/queries/rel-avito/ad-ctr.parquet')
OUTPUT=Path('/work/predictions/rel-avito/ad-ctr.npy')


def ensemble(nn,cb,pfn):
    # Average on the scale of log CTR (a monotone transform of the median).
    return np.exp(.5*np.log(nn)+.28*np.log(cb)+.22*np.log(pfn)).clip(.0001,1.)


def train_score(day):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    start=time.perf_counter()
    tr,score=build(day,SEED)
    print('Training windows:',len(tr),'with clicks:',int((tr.y_click>0).sum()),flush=True)
    print('Fitting TabPFN...',flush=True)
    pfn=tabpfn_predict(tr,score,SEED)
    torch.cuda.empty_cache()
    print('Fitting neural distribution models...',round(time.perf_counter()-start,1),'s',flush=True)
    nn=network.predict(tr,score,SEED)
    print('Fitting CatBoost...',round(time.perf_counter()-start,1),'s',flush=True)
    cb=catboost_predict(tr,score,SEED)
    avg=ensemble(nn,cb,pfn)
    out=pd.DataFrame(dict(prior=score.pre.values,network=nn,catboost=cb,tabpfn=pfn,ensemble=avg),
                     index=score.AdID.to_numpy())
    assert out.index.is_unique and np.isfinite(out.to_numpy()).all()
    print('Scored catalogue in',round(time.perf_counter()-start,1),'s',flush=True)
    return out


def validate(day, predictions):
    # Validation data are opened only after fitting and scoring have finished.
    if day==13:
        val=pd.read_parquet(TASK/'val.parquet').set_index('AdID').num_click
    else:
        events=load_events(load_ads(),day+4)
        y=future(events,day)
        val=y.y_ctr[y.y_click>0]
    result=predictions.loc[val.index].sub(val,axis=0).abs().mean()
    print('Validation day',day,len(val),'ads. MAE:')
    print(result.round(8).to_string())


def write_predictions(predictions):
    # The query file is used ONLY to look up already computed numbers.
    queries=pd.read_parquet(QUERIES)
    assert (queries['timestamp']==pd.Timestamp(START)+pd.Timedelta(days=TEST_DAY)).all()
    result=queries.AdID.map(predictions.ensemble).to_numpy(dtype=np.float64)
    assert result.shape==(len(queries),) and np.isfinite(result).all()
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    np.save(OUTPUT,result,allow_pickle=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validate',type=int,nargs='?',const=13,choices=range(7,16),
                        help='Backtest a historical cutoff (default: official validation).')
    parser.add_argument('--dry-run',action='store_true',help='Fit and score without opening queries.')
    args=parser.parse_args()
    if args.validate is not None:
        validate(args.validate, train_score(args.validate))
    else:
        predictions=train_score(TEST_DAY)
        if not args.dry_run:
            write_predictions(predictions)


if __name__=='__main__':
    main()
