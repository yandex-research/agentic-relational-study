"""Gamma/Poisson demand estimates with alternative shapes of the post-release tail."""
import numpy as np
from context import reduction
from scipy.signal import fftconvolve
from scipy.special import softmax


def bayes_features(aux, t, groups):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    N = aux['cnt']
    n = len(N)
    A = age[aux['start']]
    R = age[aux['end'] - 1]
    since = A[p] - age
    cat = groups['cat'].to_numpy()
    F = {}
    # Opportunity for a review on each past day under a baseline of constant demand.
    # Downweight new-book launches in this estimate and pool categories partially.
    M = t + 1
    nc = int(cat.max()) + 1
    count = np.bincount(age + cat[p]*M, weights=.15 + .85*(since >= 180), minlength=M*nc).reshape(nc, M)
    hist = count + .008*count.sum(0, keepdims=True)
    hist /= hist[:, :210].mean(1, keepdims=True)
    clock = hist.cumsum(1)
    F['life_exposure'] = clock[cat, A]
    F['last_exposure'] = clock[cat, R]
    for i in [1, 3, 7]:
        lag = age[aux['end'] - 1 - i]
        F[f'lag_exp_{i}'] = np.where(N > i, clock[cat, lag], M)
    grid = np.arange(M)
    gap = np.diff(d, prepend=0)
    gap[aux['start']] = 5000
    # Quality-weighted channels and a correction for clustered activity
    quality = (.5 + .5*v)*(1 - .4*aux['arc'])*(1 - .2*aux['free'])
    new = (gap > 0).astype('f')
    for tau in [140, 430, 1100]:
        e = np.exp(-grid/tau)
        ew = e.astype('f')[age]
        tot = sm(ew)
        cw = sm(ew*quality)
        unique = sm(ew*new)
        D = hist*e
        expo = D.cumsum(1)[cat, A]
        life = clock[cat, A]
        F[f'stable_{tau}'] = (tot + .5)/(expo + 35)
        F[f'organic_{tau}'] = (cw + .5)/(expo + 35)
        F[f'newday_{tau}'] = (unique + .5)/(expo + 35)
        F[f'const_ret_{tau}'] = (tot + .5)*np.log1p(91/(expo + 35))
        F[f'relative_age_{tau}'] = sm(ew*age)/np.maximum(.001, tot) - ((D*grid).cumsum(1)[cat, A]/expo)
        # Conditional timing likelihood: given how many reviews, how well does
        # each candidate decay law fit their positions relative to launch?
        logtim = sm(ew*np.log1p(since/15))
        logpost = logtim - np.log1p(A/15)*tot
        factors = [0, .55, 1.05, 1.65]
        fits = []
        rates = []
        cum = []
        for j, k in enumerate(factors):
            profile = (1 + np.arange(M + 91)/15)**(-k)
            # Accumulated exposure is a convolution in time since launch.
            denom = fftconvolve(D, profile[None, :M], axes=1)[:, :M][cat, A]/profile[A]
            future = np.convolve(profile, np.ones(91), 'valid')[1:][A]/profile[A]
            rate = future/(denom + 25)
            evidence = -k*logpost - tot*np.log(denom/expo)
            fits.append(evidence)
            rates.append(rate)
            mass = (tot + .6)*np.log1p(rate)
            cum.append(mass)
            if j in (1, 2, 3):
                pre = f'gamma{tau}_{j}'
                F[pre] = mass
                F[pre + '_q'] = (cw + .45)*rate
                F[pre + '_ll'] = evidence
                F[pre + '_days'] = (unique + .45)*rate
        weights = softmax(np.stack(fits)*.7 + np.array([.1, .2, 0, -.8])[:, None], axis=0)
        F[f'exp_slope{tau}'] = np.sum(weights*np.array(factors)[:, None], axis=0)
        F[f'exp_ratio{tau}'] = rate_mean = np.sum(weights*rates, axis=0)
        F[f'post_cum{tau}'] = np.sum(weights*cum, axis=0)
        F[f'post_mass{tau}'] = (tot + .6)*rate_mean
        F[f'post_weight{tau}'] = (cw + .5)*rate_mean
        F[f'post_d{tau}'] = (unique + .6)*rate_mean
        F[f'post_lag{tau}'] = np.sum(weights*np.exp(-np.stack(cum)), axis=0)
    return F
