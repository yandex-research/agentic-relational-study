"""Final ensemble. All members return one log-odds score per row."""
import gc
import numpy as np
import torch
import lightgbm as lgb
import xgboost as xgb

import neural
import horizon
from columns import select

THREADS = 10


def matrix(train, queries, group):
    fields = select([c for c in train.columns if c not in ('uid', 'date', 'target')], group)
    X = train.select(fields).to_numpy(order='fortran')
    Q = queries.select(fields).to_numpy(order='fortran')
    return X, Q, fields


def mlp_ensemble(train, queries, targets, seed, log):
    """Use different feature subsets, auxiliary labels, and regularization.

    Average over both initializations and a range of early epochs rather
    than tuning a checkpoint on the very small set of reactivations.
    """
    small = dict(hidden=(192, 128, 64), drop=.25, dropin=.05)
    n = len(train)
    dt = train['date'].to_numpy()
    ago = train['evt_ago'].to_numpy()
    # One variant puts somewhat more weight on examples representing
    # reactivation and on more recent snapshots of the site.
    weights = np.clip((ago + 10) / 365, .05, 1.) ** .3 * np.exp((dt - dt.max()) / 1700.)
    weighted = (targets[0], targets[1] * weights[:, None])
    simple = tuple(v[:, :1] for v in targets)
    plans = {
        'core': [
            # relative weight, optimizer seed offset, net, loss, first and last epoch
            (1, 0, {}, targets, 4, 10), (1, 1, {}, targets, 4, 10),
            (1, 0, small, targets, 4, 11), (1, 1, small, targets, 4, 11),
            (1, 2, small, weighted, 4, 11), (1, 3, small, weighted, 4, 11),
        ],
        'focus': [
            (1, 0, {}, targets, 4, 10), (1, 1, {}, targets, 4, 10),
            (1, 0, {}, simple, 4, 11), (1, 1, {}, simple, 4, 11),
        ],
        'full': [
            (1, 0, {}, targets, 3, 9), (1, 1, {}, targets, 3, 9),
        ],
    }
    logits = []
    model_weights = []
    for group, models in plans.items():
        X, V, names = matrix(train, queries, group)
        log('MLP', group, (n, len(names)), len(models), 'fits')
        A, B = neural.transform(X, V, names, agefill='age')
        del X, V
        for weight, offset, arch, labels, first, last in models:
            result = horizon.fit(A, labels, B, seed=seed + offset, epochs=last, **arch)
            pred = [z for ep, z in enumerate(result, start=1) if ep >= first]
            logits.append(np.mean(pred, axis=0))
            model_weights.append(weight)
        del A, B
    torch.cuda.empty_cache()
    return np.average(logits, weights=model_weights, axis=0)


def lgb_model(train, queries, group, seed, log):
    X, V, names = matrix(train, queries, group)
    log('LightGBM', group, X.shape)
    core = group == 'core'
    params = dict(objective='binary', metric='None', learning_rate=.06,
                  feature_fraction=.62 if core else .5, min_data_in_leaf=170 if core else 250,
                  lambda_l2=3, num_leaves=15, max_depth=6, num_threads=THREADS,
                  max_bin=96, seed=seed, verbosity=-1, force_col_wise=True, deterministic=True)
    dataset = lgb.Dataset(X, train['target'].to_numpy(), params=params)
    model = lgb.train(params, dataset, num_boost_round=440)
    return model.predict(V, raw_score=True, num_threads=THREADS)


def xgb_models(train, queries, group, seed, log):
    X, V, names = matrix(train, queries, group)
    log('XGBoost', group, X.shape)
    core = group == 'core'
    params = dict(objective='binary:logistic', device='cuda:0', tree_method='hist',
                  min_child_weight=15 if core else 20, reg_lambda=4 if core else 6,
                  max_bin=160 if core else 128, subsample=.95 if core else .87,
                  colsample_bytree=.5 if core else .55, colsample_bynode=.7 if core else .8,
                  nthread=THREADS, seed=seed)
    # Quantile cuts are fitted exclusively on the training data.
    dataset = xgb.QuantileDMatrix(X, train['target'].to_numpy(),
                                  max_bin=params['max_bin'], nthread=THREADS)
    del X
    settings = [(4, .075, 690), (3, .087, 830)] if core else [(4, .06, 500)]
    answers = []
    for depth, rate, iterations in settings:
        params.update(max_depth=depth, learning_rate=rate)
        model = xgb.train(params, dataset, num_boost_round=iterations)
        model.set_param({'device': 'cpu'})
        answers.append(model.inplace_predict(V, predict_type='margin'))
    return np.mean(answers, axis=0)


def ensemble(train, queries, targets, seed, log):
    pieces = []
    weights = []
    for weight, model, args in [
            (.70, mlp_ensemble, (targets, seed)),
            (.12, xgb_models, ('core', seed + 10)),
            (.04, xgb_models, ('base', seed)),
            (.08, lgb_model, ('core', seed)),
            (.06, lgb_model, ('base', seed))]:
        pred = model(train, queries, *args, log)
        assert pred.shape == (len(queries),) and np.isfinite(pred).all()
        pieces.append(pred)
        weights.append(weight)
        gc.collect()
    return np.average(pieces, weights=weights, axis=0)


def retention_prior(rows):
    """A small residual adjustment on the log-odds scale.

    Long-inactive accounts had the hardest rankings. In temporal backtests
    the fit tended to undervalue direct signups (compared with people who
    came from another Stack Exchange site), and some evidence of profile
    maintenance. Shrink the correction, since the effects are uncertain.
    """
    from database import days

    def col(k):
        return rows[k].to_numpy()

    dormant = np.clip(np.log1p(col('evt_ago') / 180) / 2, 0, 1)
    net_age = np.log1p(np.maximum(0, col('reg_net_gap')))
    account = dormant * (.09 * col('ex_direct_signup') - .04 * net_age / 6)
    profile = dormant * (.12 * col('pr_https') + .08 * col('ex_prevbio'))
    # AboutMe versus Autobiographer: a mismatch behaves differently in
    # the signup cohorts after the drop in same-day awards in April 2020.
    early = col('date') - col('reg_age') < days('2020-04-15')
    biography = col('ex_initbio') * np.where(early, .14 + .15 * dormant, -.10)
    return np.where(col('reg_age') >= 0, .65 * (account + profile + biography), 0.)
