"""Gradient boosted estimators for the churn and softened count targets."""
import numpy as np
from data import WORK, log


def soft_targets(labels, ts, alpha):
    if alpha == 0.:
        return labels['y'].to_numpy()
    # labels c=0, c<2, c<4, c<8. Map count bands to a smoothed no-review score.
    z = np.concatenate([np.load(WORK/f'z{t}.npy') for t in ts])
    a = alpha
    return z[:, 0]*(1 - a) + z[:, 1]*(a - a**2.5) + z[:, 2]*(a**2.5 - a**5) + z[:, 3]*(a**5)


def boost(x, y, xt, ts, v, seed=0, kind='cat', it=1300, depth=7, lr=.08, decay=500, soft=0., season=0., **kw):
    log(kind, 'seed', seed, x.shape, soft, 'half life', decay, 'iterations', it)
    ages = (v - y['t'].to_numpy()).astype('f')
    w = 2**(-ages/decay)*np.exp(season*np.cos(ages*(2*np.pi/365)))
    w = w/w.mean()
    label = soft_targets(y, ts, soft)
    if kind == 'cat':
        import catboost as cb
        opts = dict(task_type='GPU', devices='0', iterations=it, depth=depth, learning_rate=lr,
            random_seed=seed, l2_leaf_reg=4, verbose=500, border_count=128, use_best_model=False,
            gpu_ram_part=.8, allow_writing_files=False)
        opts.update(kw)
        if soft > 0:
            opts['loss_function'] = 'CrossEntropy'
        model = cb.CatBoostClassifier(**opts)
        model.fit(x.to_numpy(), label, sample_weight=w)
        p = model.predict_proba(xt.to_numpy())[:, 1]
        imp = model.feature_importances_
    elif kind == 'xgb':
        import xgboost as xgb
        opts = dict(device='cuda', objective='binary:logistic', max_depth=depth, eta=lr,
            reg_lambda=15, reg_alpha=.25, max_bin=96, seed=seed, tree_method='hist', min_child_weight=180,
            colsample_bytree=.5, colsample_bynode=.65, subsample=.85, nthread=10)
        opts.update(kw)
        data = xgb.QuantileDMatrix(x.to_numpy(order='c'), label=label, weight=w, nthread=10, max_bin=opts['max_bin'])
        model = xgb.train(opts, data, num_boost_round=it)
        p = model.predict(xgb.DMatrix(xt.to_numpy(order='c'), nthread=10))
        gains = model.get_score(importance_type='total_gain')
        imp = np.array([gains.get('f'+str(i), 0) for i in range(len(x.columns))])
    else:
        raise ValueError(kind)
    del model
    # Under Poisson arrivals E[a^c]=exp(-(1-a)*lambda).
    return p.astype(float)**(1/(1 - soft)), imp
