"""Scale-free trends, exposure-normalized rate and decaying launch effects."""
import numpy as np


def baseline(z, traffic, train=True):
    n = z['c91'];a = z['age']
    b = z['prior_rate']
    if traffic is None:
        return np.log(b)
    t, idx = np.unique(z['t'], return_inverse=True)
    ratio = np.stack([traffic.scale(tt, train)/traffic.avg(tt, 91) for tt in t]).astype('float32')
    g = ratio[idx, traffic.sg[z['pid']]]
    beta = (.55+.45*np.minimum(1, (a+1)/70))*(.55+.45*np.minimum(1, b/5))
    return np.log(b)+np.log(g)*beta


def relative(z, tr):
    # All inputs in this function are historical, through t inclusive. Adjust
    # historical rates to last-quarter traffic, also accounting for how long
    # a book has been available.
    a = z['age']
    d = a+1
    one = np.maximum(1, d)
    n = z['c91'];cnt = z['cnt']
    t, idx = np.unique(z['t'], return_inverse=True)
    ix = tr.sg[z['pid']]
    result = {}
    vol91 = np.array([tr.avg(tt, 91) for tt in t])
    def ff(arr):
        return arr.astype('float32')[idx, ix]
    def volume(k):
        return np.array([tr.avg(tt, k) for tt in t])
    for k in [7, 14, 28, 56, 182, 365, 730]:
        x = z['c%d'%k]
        v0 = vol91/volume(k)
        ratio = ff(v0.clip(.5, 2))
        result['rc%d'%k] = x*ratio
        if k != 7:
            y = n
            m = (x*ratio+1)/(np.minimum(k, one)+5)
            result['rf%d'%k] = (np.minimum(91, one)+5)*m/(y+1)
    # For EWMA forecast features compute the exact weighted exposure, age
    # truncated (also removing the day-of-week effect for brand new items).
    for k in [5, 12, 25, 48, 90, 175, 350]:
        w = np.exp(-np.arange(1100)/k)[:, None]
        e = np.stack([np.cumsum(w*tr.h[tt:tt-len(w):-1], 0) for tt in t])
        mean = e/np.cumsum(w, axis=0)[None, :, :]
        adj = (vol91[:, None, :]/mean).astype('float32')
        ratio = adj[idx, np.clip(d.astype(int)-1, 6, 1099), ix].clip(.48, 2.1)
        u = z[f'e{k}']
        result['re%d'%k] = u*ratio
        result['vrel%d'%k] = z['ev%d'%k]*ratio
        result['vfrac%d'%k] = (z['ev%d'%k]+.5)/(u+1.)
        if k>5:
            result['racc%d'%k] = (prev+.5)/(u*ratio+.5)
        prev = u*ratio
    e12, e25, e48, e90, e175, e350 = [result[f're{k}'] for k in [12, 25, 48, 90, 175, 350]]
    v12, v25, v48, v90 = [result[f'vrel{k}'] for k in [12, 25, 48, 90]]
    # An offset for the log-count model. Blend shorter- and longer-history
    # estimates, smooth sparse counts more.
    quick = ((e48+1)/22)**.55
    quick = quick.clip(.08, .99)
    rlong = (e175*.26+e90*.35+e350*.04)
    rfast = (e48*.7+e25*1.35+e12*1.7)
    rquick = (v48*1.1+v25*.8+v12*2)
    recent_decay = (e25+.4)/(.29*e90+1)
    level = rfast*quick+(1-quick)*rlong
    adj = np.maximum(.12, 1-np.exp(-(d+6)/56))
    level /= (adj+.04)
    # Penalize forecasts for a steeply declining launch, slightly shrink
    # the largest positive gradients.
    rate = (.74*level+.26*rquick/(.2+.65*adj))*(recent_decay.clip(.4, 1.3)**.23)
    result['prior_rate'] = np.maximum(.99, .48+rate)
    result['prior_raw'] = np.maximum(.7, .4+level)
    result['rvfast'] = rfast
    result['rvlong'] = rlong
    result['rvquick'] = rquick
    result['rel_ql'] = (rfast+1)/(rlong+1)
    result['rel_ve'] = (rquick+.5)/(rfast+.5)
    for k, ex in [(7, e12), (28, e25), (56, e48), (91, e90)]:
        cntk = n if k == 91 else result['rc%d'%k]
        result['rise%d'%k] = (cntk+.5)/(ex+.5)
    for k in [7, 28, 91]:
        x = z['c%d'%k];v = z['v%d'%k]
        result['never%d'%k] = x*np.maximum(0, 1-z['star%d'%k]-z['free%d'%k])
        result['pstar%d'%k] = x*z['star%d'%k]
        result['urs%d'%k] = (x-v+.5)/(z['u91']+.5)
        result['vrs%d'%k] = (v+.5)/(z['v91']+.5)
    for k in [3, 7, 14, 28, 56, 91]:
        adj = np.maximum(2, np.minimum(k, d)+1)
        result['cvel%d'%k] = z['c%d'%k]/adj
        result['pctl%d'%k] = (z['c%d'%k]+.25)/(cnt+.5)
    for k in [1, 3, 7, 14, 28]:
        result['gap%d'%k] = np.maximum(0, z['c%d'%(k*2)]-z['c%d'%k]) if k in [1, 7, 14, 28] else z['c7']-z['c3']
    result['span'] = a-z['r1']
    result['spanv'] = z['firstv']-z['rv']
    result['lag_v'] = np.where(z['firstv']<0, d, a-z['firstv'])
    result['vdisp'] = np.maximum(0, z['firstv']-z['qt25'])
    result['alivers'] = np.maximum(0, z['qt5']-z['qt95'])
    result['author_to_book'] = (z['author_c91']+1)/(cnt+1)
    result['authlaunch'] = (z['author_max91avg820']+3)/(cnt+2)
    result['launchvel'] = z['c7']/(3+np.minimum(7, np.maximum(0, z['firstv'])))
    result['nonarc'] = (1-z['arc4096'])*cnt
    result['dyn_age'] = np.minimum(a, np.maximum(z['firstv'], z['qt5']))
    result['ratio91max'] = (n+1)/(z['max28']+1)
    return {k:v.astype('float32', copy=False) for k, v in result.items()}
