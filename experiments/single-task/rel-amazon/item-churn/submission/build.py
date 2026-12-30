"""Frozen snapshots of the database. Queries are never used to construct features."""
import numpy as np
import polars as pl
import time
from data import TEST, WORK, load_products, log, product_groups, static_base, task_table, to_date, to_day
from features import hist_features, get_labels, save_data, save_subset, snapshot
from intensity import intensity_features
from catalogue import catalogue_features
from context import audience_features, text_features, customers
from cohort import cohort_features
from text import with_text
from details import detailed_static, user_segments, market_features
from season import season_features, title_matrix
from graph import graph_features
from horizon import exposure_features, readership_features
from bayes import bayes_features
from events import sequence, aux_labels
from panel import panel_sequence

BLOCKS = 'huxgcisbmjk'


def make_blocks(aux, t, shared):
    g, un, anon = shared['groups'], shared['un'], shared['anon']
    return {
        'h':lambda:hist_features(aux, t),
        'i':lambda:intensity_features(aux, t),
        'x':lambda:text_features(aux, t),
        'u':lambda:audience_features(aux, t, un, anon),
        'g':lambda:catalogue_features(aux, t, g),
        'c':lambda:cohort_features(aux, t, un),
        's':lambda:season_features(aux, t, g, shared['words']),
        'b':lambda:graph_features(aux, t, un, g),
        'm':lambda:market_features(aux, t, g, shared['seg']),
        'j':lambda:exposure_features(aux, t, g, shared['years']) | readership_features(aux, t, g, un),
        'k':lambda:bayes_features(aux, t, g),
    }


def prepare(end):
    prod = load_products()
    n = len(prod)
    g = product_groups(prod)
    un, anon = customers()
    if not (WORK/'static.parquet').exists():
        static_base(prod, g).write_parquet(WORK/'static.parquet')
    if not (WORK/'extra.parquet').exists():
        detailed_static(prod, g).write_parquet(WORK/'extra.parquet')
    years = pl.read_parquet(WORK/'static.parquet', columns=['titleyear'])['titleyear'].to_numpy()
    shared = dict(groups=g, un=un, anon=anon, seg=user_segments(), words=title_matrix(prod), years=years)
    return with_text(end), shared


def build_one(rev, shared, t, labels, blocks=BLOCKS, training=True):
    log('Feature snapshot', to_date(t))
    before = time.time()
    ids = save_data(labels)
    n = len(shared['groups'])
    if training:
        targets = aux_labels(t, rev, ids, n)
        assert (targets[:, 0] == labels['y'].to_numpy()).all()
        np.save(WORK/f'z{t}.npy', targets)
    aux = snapshot(rev, t, n)
    ops = make_blocks(aux, t, shared)
    for key in blocks:
        if not (WORK/f'{key}{t}.parquet').exists():
            F = ops[key]()
            save_subset(F, ids, key, t)
            del F
    if not (WORK/f'e{t}.npy').exists():
        np.save(WORK/f'e{t}.npy', sequence(aux, t, ids, shared['un']))
    if not (WORK/f'panel{t}.npy').exists():
        np.save(WORK/f'panel{t}.npy', panel_sequence(aux, t, ids, shared['groups'], shared['un']))
    log('Snapshot complete', t, 'rows', len(ids), 'sec', round(time.time() - before, 1))


def train_days(last, quarters=10, aug=(0, 30, 61)):
    return sorted([last - i*91 - a for i in range(quarters) for a in aug], reverse=True)


def build_dataset(end, ts):
    assert max(ts) + 91 <= end
    rev, shared = prepare(end)
    source = task_table('train')
    if end == to_day(TEST):
        source = pl.concat([source, task_table('val')])
    source = source.filter(pl.col('t') + 91 <= end)
    # Score the catalogue, including dormant items. No inference-time sampler.
    n = len(shared['groups'])
    items = pl.DataFrame(dict(p=np.arange(n, dtype='i'), t=np.full(n, end, 'i'), y=np.full(n, -1., 'f')))
    build_one(rev, shared, end, items, training=False)
    for t in ts:
        build_one(rev, shared, t, get_labels(t, source, rev))
    log('Features done')
