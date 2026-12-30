"""Fit the ensemble to historical trials, then score independently."""
import gc
import numpy as np
import torch
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from tabpfn import TabPFNClassifier, TabPFNRegressor

from columns import VIEWS

CHECKPOINT = '/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors'


def matrix(df, view, compress=False):
    z = df[VIEWS[view]].copy()
    if compress:
        count_prefix = ('en_', 'len_', 'src_n', 'src_en', 'k_mass', 'kmass_', 'kmax_', 'n_')
        freqs = ('age', 'enrollment', 'arms', 'src_age', 'sites', 'criteria_numbers',
                 'max_duration', 'desc_duration')
        for k in z.columns:
            if k.startswith(count_prefix) or k in freqs:
                z[k] = np.log1p(10*z[k].clip(lower=0))
    return np.ascontiguousarray(z.to_numpy(dtype=np.float32))


def pfn(x, target, q, variant, seed, estimators):
    """The support set, including all preprocessing, is frozen in fit().
    Query rows in TabPFN v3.5 do not attend to each other. Use fixed-sized
    prediction blocks too, so even the matrix kernel shapes are fixed.
    """
    config = dict(model_path=CHECKPOINT, device='cuda', n_estimators=estimators,
                  ignore_pretraining_limits=True, fit_mode='fit_with_cache',
                  random_state=seed)
    if variant == 'reg':
        # Smooth strength-of-evidence target. Predicting it gives an
        # alternative ranking. Secondary p-values are *only* supervision.
        t = (.46*target.y + .15*target.strong + .15*target.frac
             + .24*target.sec_rate.fillna(.45)).to_numpy()
        model = TabPFNRegressor(**config)
    else:
        if variant == 'tier':
            # Split the positive class into weak and strong positives.
            t = (target.y + target.strong).to_numpy(dtype=int)
        elif variant == 'binary':
            t = target.y.to_numpy(dtype=int)
        else:
            raise ValueError(variant)
        model = TabPFNClassifier(**config)
    model.fit(x, t)
    result = []
    block = 256
    for pos in range(0, len(q), block):
        chunk = q[pos:pos+block]
        v = np.pad(chunk, ((0, block-len(chunk)), (0, 0)))
        if variant == 'reg':
            # Rescale toward the observed base rate of the task label.
            p = np.clip(model.predict(v) + .095, .01, .99)
        else:
            p = 1. - model.predict_proba(v)[:, 0]
        result.append(p[:len(chunk)])
    return np.concatenate(result).astype(np.float64)


def boosting(x, target, q, seed, reps):
    raw = []
    for i in range(reps):
        model = CatBoostClassifier(iterations=210, depth=5, learning_rate=.055,
                                   l2_leaf_reg=4, rsm=.7, random_seed=seed+i,
                                   thread_count=8, verbose=False,
                                   allow_writing_files=False)
        model.fit(x, target.y.to_numpy())
        raw.append(model.predict(q, prediction_type='RawFormulaVal'))
    return expit(np.mean(raw, axis=0))


def component(train, target, query, view, task, compress, reps, seed):
    x = matrix(train, view, compress)
    q = matrix(query, view, compress)
    if task == 'cat':
        return boosting(x, target, q, seed, reps)
    p = pfn(x, target, q, task, seed, reps)
    gc.collect()
    torch.cuda.empty_cache()
    return p


# view, training label / model, log-transform counts, ensemble size, seed offset, weight
SPECS = [
    ('brief', 'tier',   False, 12, 0,  .25),
    ('mid',   'tier',   True,  10, 0,  .16),
    ('slim',  'tier',   False, 10, 0,  .12),
    ('brief', 'reg',    True,  10, 0,  .10),
    ('mid',   'reg',    False, 10, 0,  .10),
    ('slim',  'binary', True,   8, 41, .07),
    ('brief', 'cat',    False, 12, 0,  .07),
    ('slim',  'cat',    False, 12, 0,  .06),
]
GP_WEIGHT = .07


def adjustment(x):
    """Small log odds corrections for trial setting and plausibility."""
    academic = 1. - x.industry
    delta = (.15*x.academic_prior + .12*(x.reach-.06) + .09*(x.matched-.3)
             + .08*x.industry*(.5-x.uncertain)
             + .05*x.industry*(.5-x.masked_comparison)
             + .05*academic*(x.mandatory-.5) + x.pathogen)
    return delta.to_numpy()


def predict(train, target, query, seed, log=print):
    assert np.isclose(sum(row[-1] for row in SPECS) + GP_WEIGHT, 1.)
    total = GP_WEIGHT*np.clip(query.gp_rich_soft.to_numpy(dtype=float)+.09, .01, .99)
    for view, task, compress, reps, offset, w in SPECS:
        p = component(train, target, query, view, task, compress, reps, seed+offset)
        total += w*p
        log('Scored', view, task)
    return expit(logit(total.clip(.001, .999)) + adjustment(query))
