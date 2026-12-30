"""Offline entry point. Use --validate for the 2020-10-01 backtest."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
os.environ.setdefault('OMP_NUM_THREADS', '3')

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

from timeline import History, VAL, TEST, HORIZON, day, date
from features import snapshot
from details import Details
from topics import Topics
from sequence import sequence, aux_labels
from model import (Config, COMPACT, RICH, CONTEXT, DETAIL, fit_group,
                   sequence_tensors)


FIRST = day('2014-01-01')
STEP = 13
# Weights, not probabilities: averaged in expected-vote space, followed by
# a single decision about the median. Both calendar treatments are used.
GROUPS = {
    'compact': (.18, Config(COMPACT)),
    'context': (.13, Config(COMPACT+CONTEXT, recency=650)),
    'calendar': (.15, Config(COMPACT, calendar=True)),
    'ranked': (.16, Config(COMPACT, calendar=True, crps=.75)),
    'tabular': (.10, Config(RICH, gru=False)),
    'aug_rich': (.15, Config(RICH+CONTEXT+DETAIL, augmented=True)),
    'aug_cal': (.13, Config(COMPACT, augmented=True, calendar=True)),
}
COLUMNS = list(dict.fromkeys(['stamp','id','sin','cos'] +
                            [x for _,g in GROUPS.values() for x in g.cols]))


def setup(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def screen(df):
    # Median-zero policy for threads with very little historical signal.
    return ((df.base>.16) | (df.u730>=4) | (df.qtotal>=14) |
            (df.bountylast<=9) | ((df.age<6)&(df.qtotal>=2)) | (df.q0>=2))


def make_frame(db, details, topics, t, labeled):
    # All rows are constructed from the historical DB, not from task queries.
    df = snapshot(db,t)
    df = df.loc[screen(df)].reset_index(drop=True)
    ids = df.id.values
    extra = details.snapshot(db,t,ids)
    context = topics.asof(db,t,ids)
    data = pd.concat([df,extra.drop(columns='id'),context.drop(columns='id')], axis=1)
    data = data[COLUMNS].copy()
    data['stamp'] = int(t)
    if labeled:
        data['y'] = db.target(t)[db.index[ids]]
        data = pd.concat([data,aux_labels(db,t,ids)],axis=1)
    s = sequence(db,t,ids).astype(np.float16)
    return data,s


def build(t):
    start = time.monotonic()
    print('Database cutoff', date(t), flush=True)
    db = History(t)
    details = Details(db)
    topics = Topics(db)
    # Aligned with the RelBench training snapshots, with extra origins in
    # between. Do not construct labels that extend past the database cutoff.
    times = [r for r in range(VAL,FIRST-1,-STEP) if r+HORIZON<=t]
    ds, seqs = [], []
    for i,r in enumerate(reversed(times)):
        df, s = make_frame(db,details,topics,r,True)
        ds.append(df)
        seqs.append(s)
        if i%20 == 0:
            print('History', i+1, '/', len(times), date(r),
                  int(time.monotonic()-start), 'sec', flush=True)
    future, seq_future = make_frame(db,details,topics,t,False)
    return pd.concat(ds,ignore_index=True), np.concatenate(seqs), future, seq_future


def predictions_by_group(train, seq, future, seq_future, t, seed, verbose=True):
    assert train.stamp.max()+HORIZON<=t
    assert len(seq)==len(train) and len(seq_future)==len(future)
    pred = {}
    for use_aug in (False, True):
        if use_aug:
            d = train
            sx = seq
        else:
            use = ((VAL-train.stamp.values)%HORIZON)==0
            d = train.loc[use].reset_index(drop=True)
            sx = seq[use]
        if verbose:
            print('Training examples:', len(d), flush=True)
        x, xt = sequence_tensors(sx, seq_future)
        for name, (_,cfg) in GROUPS.items():
            if cfg.augmented != use_aug:
                continue
            pred[name] = fit_group(d,future,x,xt,cfg,t,seed)
            if verbose:
                print('Finished', name, flush=True)
        del x, xt
    return pred


def decision(rates, age):
    mean = sum(weight*rates[name] for name,(weight,_) in GROUPS.items())
    # For these mildly overdispersed counts the first median switch is
    # around 0.8, and successive ones are spaced about one vote apart.
    # Young threads are burstier and are somewhat more likely to stay at 0.
    cut = .78 + .16*np.clip(1.-age/500.,0.,1.)
    return np.floor(np.maximum(mean + (1.-cut), 0.))


def predict(t, seed):
    train, seq, future, seq_future = build(t)
    rates = predictions_by_group(train,seq,future,seq_future,t,seed)
    values = decision(rates,future.age.values)
    assert np.isfinite(values).all()
    return pd.Series(values, index=future.id.values)


def main():
    seed = int(os.environ.get('EVALUATION_SEED','0'))
    setup(seed)
    if '--validate' in sys.argv:
        # Optional earlier holdout, indexed in whole quarters before VAL.
        i = sys.argv.index('--validate') + 1
        back = int(sys.argv[i]) if i < len(sys.argv) else 0
        assert 0 <= back < 12
        t = VAL - back*HORIZON
        pred = predict(t,seed)
        split = 'train' if back else 'val'
        val = pd.read_parquet(f'/input/relbench/rel-stack/tasks/post-votes/{split}.parquet')
        val = val.loc[val.timestamp==pd.Timestamp(date(t))]
        p = pred.reindex(val.PostId,fill_value=0.).to_numpy()
        print('Validation MAE:', np.mean(np.abs(p-val.popularity.to_numpy())))
        return
    query_path = Path('/input/queries/rel-stack/post-votes.parquet')
    if not query_path.is_file():
        raise FileNotFoundError(query_path)
    pred = predict(TEST,seed)
    # Queries are used only for the final key lookup, after fitting and scoring.
    queries = pd.read_parquet(query_path,columns=['PostId'])
    out = pred.reindex(queries.PostId,fill_value=0.).to_numpy(dtype=np.float64)
    dest = Path('/work/predictions/rel-stack/post-votes.npy')
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.save(dest,out)


if __name__ == '__main__':
    main()
