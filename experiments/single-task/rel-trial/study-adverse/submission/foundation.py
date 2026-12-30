"""Quantile regressors and fixed ensemble configuration."""
import gc
import numpy as np
import torch

from columns import CORE, KNN, RICH, FOCUS, EXTRA, HISTORY, META


CHUNK = 1024
QUANTILES = [.45, .50, .53, .56]
TABPFN_WEIGHTS = '/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors'

# family, columns, rate transform, estimators, seed offset, blend weight
TEXT = CORE + KNN
AUX = FOCUS + EXTRA + HISTORY
MODELS = [
    ('tabpfn', TEXT,        'sqrt', 8, 0, .20),
    ('tabpfn', TEXT + RICH, 'log',  8, 0, .13),
    ('tabpfn', TEXT + META, 'sqrt', 8, 3, .21),
    ('tabpfn', AUX,         'sqrt', 8, 2, .15),
    ('kumo',   TEXT,        'sqrt', 8, 0, .10),
    ('kumo',   TEXT,        'log',  8, 1, .09),
    ('kumo',   AUX,         'sqrt', 8, 2, .06),
]
DENSE_WEIGHT = .06


def tabpfn(context, y, query, estimators, seed):
    from tabpfn import TabPFNRegressor

    model = TabPFNRegressor(
        model_path=TABPFN_WEIGHTS, device='cuda', ignore_pretraining_limits=True,
        n_estimators=estimators, random_state=seed, fit_mode='fit_with_cache',
        # Do not let transient free GPU memory select numerical kernels.
        memory_saving_mode=True, inference_config={'FINGERPRINT_FEATURE': False},
    )
    model.fit(context, y)
    results = []
    for i in range(0, len(query), CHUNK):
        v = query[i:i+CHUNK]
        # Both models condition each query on the training context only.
        # Keep identical tensor shapes even on the last block.
        batch = np.concatenate([v, context[:CHUNK-len(v)]])
        q = model.predict(batch, output_type='quantiles', quantiles=QUANTILES)
        results.append(np.stack(q, axis=1)[:len(v)])
    return np.concatenate(results)


def kumo(context, y, query, estimators, seed):
    from sdm.models.kumo.tabular import KumoTabular

    torch.manual_seed(seed)
    model = KumoTabular(task='regression', size='large', device='cuda')
    xt = torch.tensor(context, dtype=torch.float32, device='cuda')
    yt = torch.tensor(y, dtype=torch.float32, device='cuda').view(-1, 1)
    cols = [int(round(q*1000))-1 for q in QUANTILES]
    results = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model.fit(xt, yt, num_estimators=estimators)
        for i in range(0, len(query), CHUNK):
            v = query[i:i+CHUNK]
            batch = torch.tensor(np.concatenate([v, context[:CHUNK-len(v)]]), device='cuda')
            q = model.predict(batch).numerical[:, cols]
            results.append(q[:len(v)].float().cpu().numpy())
    return np.concatenate(results)


def calibration(z, family):
    """Approximate the conditional median. Small calibration offsets
    account for underprediction in actively monitored drug trials and
    more conservative estimates in large non-industry studies."""
    primary = (z.industry>0) & (z.drug>0) & (z.cvd==0) & (z.vaccine_pop==0)
    poor = primary & (z.poor_onc>0) & (z.onc_rx>0)
    cv = (z.cvd>0) & (z.enroll>1000) & (z.onc_rx==0)
    low = ((z.drug==0) | (z.industry==0)) & (z.enroll>1000)
    if family == 'tabpfn':
        return np.select([poor, primary, cv, low], [.56, .55, .49, .50], .527)
    return np.select([poor, primary, cv, low], [.55, .51, .45, .45], .47)


def interpolate(q, desired):
    levels = np.array(QUANTILES)
    j = np.searchsorted(levels, desired).clip(1, len(levels)-1)
    i = np.arange(len(desired))
    w = (desired-levels[j-1]) / (levels[j]-levels[j-1])
    return q[i,j-1]*(1-w) + q[i,j]*w


def release():
    gc.collect()
    torch.cuda.empty_cache()


def ensemble(z, g, dense_pred, seed, log=print):
    n = len(g)
    qz = z.iloc[n:]
    # The historical target is a sum, not a union, of serious events
    # and deaths. Reporting of deaths became almost universal after the
    # Final Rule. Condition on the reporting regime of the historical
    # targets; always request the modern (both reported) prediction.
    training = z.iloc[:n].copy()
    training['reports_deaths'] = g.deaths.notna().to_numpy(dtype='float32')
    qz = qz.assign(reports_deaths=np.float32(1.0))
    rate = (g.y/training.enroll).clip(upper=2).to_numpy()
    out = dense_pred * DENSE_WEIGHT
    assert abs(sum(m[-1] for m in MODELS) + DENSE_WEIGHT - 1.) < 1e-6
    for family, cols, form, nt, offset, weight in MODELS:
        log(f'{family}, {len(cols)} columns, {form}, {nt} estimators')
        selected = cols + ['reports_deaths']
        # Materialize the training context separately, with fixed strides.
        context = np.array(training[selected], dtype=np.float32, order='F', copy=True)
        query = np.array(qz[selected], dtype=np.float32, order='F', copy=True)
        y = rate**.5 if form == 'sqrt' else np.log1p(80*rate)
        model = tabpfn if family == 'tabpfn' else kumo
        levels = calibration(qz, family)
        scores = []
        # Bound peak cache memory, use independent ensemble seeds.
        for j in range(0, nt, 4):
            q = model(context.copy(order='F'), y, query, 4, seed+offset+101*(j//4))
            q = np.clip(q, 0., None)
            q = q**2 if form == 'sqrt' else np.expm1(q)/80.
            scores.append(interpolate(q, levels))
            release()
        out = out + np.mean(scores, axis=0)*qz.enroll.to_numpy()*weight
    return out
