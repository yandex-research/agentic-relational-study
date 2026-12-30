"""Offline entry point. Use --validate for the earlier, fully labelled cutoff."""
import os
import argparse
import gc
from pathlib import Path

for name in ['POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '12'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import polars as pl
import torch

from data import ROOT, VAL, TEST, dayno
from inputs import Baskets, Sequences, event_inputs
from pipeline import features, progress
from sequence import fit, seed_all
from survival import Objective


# (wardrobe features, training objective, network). Vary the segmentation
# of demand and the definition of a reorder. A minority of models omit the
# forecast of the market mix. Equal weights within and across seed runs.
RECIPES = [
    ('base', dict(kind='basic'), {}),
    ('base', dict(kind='swim', mark='sku', mix=.85, cohort=.4, auxch=.6, trend=.3), {}),
    ('base', dict(kind='trend', auxch=.6), {}),
    ('base', dict(kind='basic'), dict(rank=True, drop=.27)),
    ('base', dict(auxch=.8), {}),
    ('selected', dict(kind='cross', mix=.9, adapt=.8, offset=.9, auxch=.55), dict(drop=.30)),
    ('selected', dict(kind='tier', auxch=.65, window=7), dict(drop=.32)),
    ('selected', dict(kind='swim', mix=.9, auxch=.65), dict(rank=True)),
    ('all', dict(kind='basic', auxch=.8), {}),
    ('all', dict(mark='sku', auxch=.8), dict(drop=.30)),
]
N_REPEATS = 2


def ensemble(end, seed, members):
    seed_all(seed)
    e, t, a, s, v = features(end)
    baskets = Baskets(e, t, a, v, end)
    blocks = Sequences(e, end)
    del t, a, v
    gc.collect()
    torch.cuda.empty_cache()
    progress('packed', len(blocks.train), 'training sequences')
    scores = {}
    prev = None
    # Group by input representation to avoid transforming the same data twice.
    todo = sorted(range(members), key=lambda k: k % len(RECIPES))
    for k in todo:
        group, objective, model = RECIPES[k % len(RECIPES)]
        if group != prev:
            x = event_inputs(s, end, None if group == 'base' else group)
            prev = group
        obj = Objective(e, s, end, **objective)
        member_seed = seed + 1009 * k
        progress('model', k, group, objective, model, 'seed', member_seed)
        scores[k] = fit(x, baskets, obj, blocks, member_seed, **model)
        del obj
    ids = e['cid'].to_numpy()[blocks.positions]
    return ids, np.stack([scores[k] for k in range(members)])


def lookup(query, end, ids, scores):
    """Gather the scores without sorting or altering the query rows."""
    if 'timestamp' in query.columns:
        assert (query.select(dayno(pl.col('timestamp'))).to_series() == end).all()
    uid = query['customer_id'].to_numpy()
    ix = np.searchsorted(ids, uid)
    assert (ix < len(ids)).all() and (ids[ix] == uid).all()
    rows = scores[:, ix]
    p = rows.mean(axis=0, dtype=np.float64)
    assert p.shape == (len(uid),) and ((0 <= p) & (p <= 1)).all()
    return p, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true', help='use Sep 7 instead of Sep 14')
    parser.add_argument('--members', type=int, default=N_REPEATS*len(RECIPES))
    args = parser.parse_args()
    if args.members < 1:
        raise ValueError('Need at least one model')
    end = VAL if args.validate else TEST
    seed = int(os.environ.get('EVALUATION_SEED', '0'))
    ids, scores = ensemble(end, seed, args.members)

    # Only now read the queries: no query-dependent fitting, preprocessing,
    # calibration, or inference. Lookup handles repeats and any query order.
    if args.validate:
        path = ROOT / 'tasks/user-churn/val.parquet'
    else:
        path = Path('/input/queries/rel-hm/user-churn.parquet')
    query = pl.read_parquet(path)
    p, scores = lookup(query, end, ids, scores)
    if args.validate:
        from sklearn.metrics import roc_auc_score
        y = query['churn'].to_numpy()
        for k, row in enumerate(scores):
            progress('member', k, 'AUROC', roc_auc_score(y, row))
        progress('validation AUROC', roc_auc_score(y, p))
        np.save('/work/validation_members.npy', scores)
    else:
        target = Path('/work/predictions/rel-hm/user-churn.npy')
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, p)


if __name__ == '__main__':
    main()
