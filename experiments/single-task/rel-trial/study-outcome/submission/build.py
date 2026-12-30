"""Prepare point-in-time features for training and prediction."""
import numpy as np
import pandas as pd
import torch

import data
import features
import clinical
import expert
import pharm
import setting
import history
import cohort
import precedent
import transfer
from columns import VIEWS


def build(through, queries, log=print):
    """The only inputs from the query table are nct_id and timestamp.
    Queries are used only to look up/compute rows. All reference cohorts are
    constructed from the frozen database, independently of the query list.
    """
    # Cache identical key lookups if the same study is requested repeatedly.
    # The task has a single fixed origin, including for repeated requests.
    assert (queries.timestamp == through).all()
    labels = data.labels(through, queries.drop_duplicates('nct_id'))
    db = data.Database(through)
    d = db.examples(labels)
    hist = history.history_table(through)
    log('Loaded registry and historical results')
    st = features.static(db, d)
    src = history.registry(db, d, hist)
    log('Study, recruitment, and sponsor history features')
    cl = clinical.make(db, d)
    e = pd.concat([expert.priors(d, st, cl, src), expert.numbers(d)], axis=1)
    log('Indication, clinical design, and expert priors')
    ph = pharm.make(db, d, st, cl, e)
    protocol = setting.make(d, st, cl, e, ph)
    x = pd.concat([st, cl, e, src, protocol, ph], axis=1)
    x['pathogen'] = setting.pathogen_prior(d)
    log('Pharmacology and protocol features')
    traj = cohort.make_features(db, d)
    log('Registry similarity and study trajectories')
    prev = precedent.context(db, d, hist)
    log('Prior analyses and power features')
    gp = transfer.transfer(db, d, x, labels, hist)
    torch.cuda.empty_cache()
    log('Historical kernel predictions')
    x = pd.concat([x, traj, prev, gp], axis=1)
    assert x.index.equals(labels.index) and x.columns.is_unique
    assert np.isfinite(x[list(set().union(*VIEWS.values()))].to_numpy()).all()
    train = labels.outcome.notna()
    targets = hist.loc[labels.index[train], ['y', 'strong', 'frac', 'sec_rate', 'pv']].copy()
    assert (targets.y.values == labels.outcome.loc[train].values).all()
    return x.loc[train], targets, x.loc[~train].reindex(queries.nct_id)
