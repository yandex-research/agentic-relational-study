"""Partial pooling for profiles with no visit history."""
import numpy as np
import scipy.sparse as sp
from scipy.special import logit, expit
from scipy.optimize import minimize


def browser_log_odds(users, examples, freeze):
    """Regularized browser effects shared between cold and returning visitors.

    Use a separate intercept for each time, horizon and prior activity status.
    Only transfer the browser effects to the target date. The priors are
    narrower than generic ones, in part because the daily cohorts overlap.
    """
    ua, os, family, device = [users[c].to_numpy() for c in ('ua', 'osid', 'family', 'device')]
    freq = np.bincount(ua+1)[ua+1]
    terms = [
        (family, .20, .12), (os, .13, .10), (device, .08, .12),
        (100*family+os, .12, .10), (ua, .09, .10),
        (np.log2(freq).astype(int), .04, .05)
    ]
    shared, extra = [], []
    for key, std, std_cold in terms:
        idx = np.unique(key,return_inverse=True)[1]
        block = sp.csr_matrix((np.ones(len(key)),(np.arange(len(key)),idx)))
        shared.append(block*std)
        extra.append(block*std_cold)
    shared = sp.hstack(shared,format='csr')
    extra = sp.hstack(extra,format='csr')
    use = (examples.cut+examples.horizon<=freeze)&(examples.warm|examples.cold)
    obs = examples[use]
    ids = obs.id.values
    y = obs.y.values.astype(float)
    cold = obs.cold.values.astype(float)
    # Use all 4-day cohorts plus the most recent 2-day window.
    weights = np.where(obs.horizon==4, 1., 1.8)
    idx = np.unique(obs.cut.values*10+obs.horizon.values*2+cold,return_inverse=True)[1]
    nx = np.bincount(idx)
    base = logit((np.bincount(idx,weights=y)+.5)/(nx+1.))
    intercept = sp.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)))
    X = sp.hstack([shared[ids],extra[ids].multiply(cold[:,None]),intercept],format='csr')
    k = shared.shape[1]
    penalty = np.r_[np.full(2*k,2.4),np.zeros(len(nx))]
    scale = np.sqrt(X.power(2).T@(.1*weights)+penalty).clip(.01)

    def objective(a):
        b = a/scale
        z = X@b
        nll = np.sum(weights*(np.logaddexp(z,0)-y*z))+.5*np.dot(b*penalty,b)
        grad = (X.T@(weights*(expit(z)-y))+penalty*b)/scale
        return nll,grad

    init = np.r_[np.zeros(2*k),base]
    sol = minimize(objective,init*scale,method='L-BFGS-B',jac=True,options={'ftol':1.e-10})
    coef = sol.x/scale
    z = shared@coef[:k] + extra@coef[k:2*k]
    return z-z.mean()
