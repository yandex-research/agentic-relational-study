"""Per-question historical features. No query table is needed here."""
import numpy as np
import pandas as pd
from timeline import day


def vote_signals(x, i):
    """x = thread-days with vote activity. Return soft counts of repeatable traffic."""
    q, a = x.qu[i], x.au[i]
    both = (q>0) & (a>0)
    u = (q+a>0)
    # Separate less repeatable bursts of attention resulting from site activity
    # (posting a new answer, getting a bounty, being bumped to front page etc).
    quiet = ((x.age[i] >= 7) & (x.edit[i] >= 2) & (x.bty[i] > 8) &
             (x.tweet[i] >= 2) & (x.link[i] >= 2))
    w = np.minimum.reduce([np.where(x.age[i] <= 1, .003, np.where(x.age[i]<6, .08, 1.)),
                           np.where(x.edit[i]==0, .10, np.where(x.edit[i]==1, .25, 1.)),
                           np.where(x.bty[i]<=8, .05, 1.), np.where(x.tweet[i]<2, .2, 1.),
                           np.where(x.link[i]==0, .25, np.where(x.link[i]==1, .6, 1.))])
    sq = (q>0) + .55 * np.minimum(2, np.maximum(q-1,0))
    sa = (a>0) + .10 * np.minimum(2, np.maximum(a-1,0))
    mix = w * (.72*sq + .32*sa - .20*both)
    return u, both, quiet, w, sq, sa, mix


def snapshot(db, t):
    assert t <= db.until
    x = db.days
    s = x.until(t)
    idx = x.q[s]
    age = t - db.qday
    lag = t - x.d[s]
    qu, au = x.qu[s], x.au[s]
    u, both, quiet, w, sq, sa, mix = vote_signals(x, s)
    f = {}
    def ct(x): return db.cnt(idx, x)
    def last(q, lag):
        a = np.full(db.n, 9999, dtype='int32')
        np.minimum.at(a, q, lag)
        return a
    f['age'] = age
    f['qtotal'] = ct(qu)
    f['atotal'] = ct(au)
    f['qinit'] = ct(qu * (x.age[s] <= 6))
    f['ainit'] = ct(au * (x.age[s] <= 6))
    f['qdown'] = ct(x.qd[s])
    f['adown'] = ct(x.ad[s])
    f['both'] = ct(both & quiet)
    f['usilent'] = ct(u & quiet)
    f['qclean'] = ct(qu * quiet)
    f['aclean'] = ct(au * quiet)
    f['qboost'] = ct(qu * (~quiet) * (x.age[s]>6))
    f['aboost'] = ct(au * (~quiet) * (x.age[s]>6))
    f['qlast'] = last(idx[qu>0], lag[qu>0])
    f['alast'] = last(idx[au>0], lag[au>0])
    f['ulast'] = last(idx[u & quiet], lag[u & quiet])
    f['qulast'] = last(idx[(qu>0) & quiet], lag[(qu>0) & quiet])
    f['q0'] = db.cnt(db.y.q[db.y.between(t,t+1)])
    k = lag<=730
    f['u730'] = db.cnt(idx[k], u[k] & quiet[k])
    # Discounted arrival rates at several memory scales, allowing for
    # differing observation durations. Units: votes per prediction horizon.
    for tau in [85,240,600]:
        g = np.exp(-lag/tau)
        norm = 91 / (tau * (-np.expm1(-age.clip(0)/tau)) + 50)
        f[f'eq{tau}'] = ct(g*w*sq) * norm
        f[f'ea{tau}'] = ct(g*w*sa) * norm
        f[f'eb{tau}'] = ct(g*w*both) * norm
        f[f'eu{tau}'] = ct(g*quiet*u) * norm
        f[f'em{tau}'] = ct(g*mix) * norm
    f['ratio'] = (f['qclean']+2) / (f['usilent']+3)
    f['ratio_a'] = (f['aclean']+2) / (f['usilent']+3)
    f['trend'] = (f['em85']+.1) / (f['em600']+.1)
    f['base'] = .57*f['em240'] + .43*f['em600']
    f['qbase'] = .57*f['eq240'] + .43*f['eq600']
    f['linkday'] = ct(u & (x.link[s] <= 1))
    f['edday'] = ct(u & (x.edit[s] <= 1) & (x.age[s]>6))
    # Non-vote histories. For the decays, ignore activity around initial
    # posting since comments/answers on *older* threads better reflect reach.
    for pre, stream in [('ans',db.answers), ('cm',db.cm), ('in',db.inc)]:
        part = stream.until(t)
        d, q = stream.d[part], stream.q[part]
        f[pre] = db.cnt(q)
        f[pre+'last'] = last(q, t-d)
        f[pre+'old'] = db.cnt(q[d-db.qday[q] >= 30])
        f[pre+'rate'] = db.cnt(q, np.exp((d-t)/400)*(d-db.qday[q]>=14))
    r = db.cm.until(t)
    f['cma'] = db.cnt(db.cm.q[r][db.cm.a[r]])
    r = db.h.until(t)
    f['edit'] = db.cnt(db.h.q[r][db.h.kind[r]<=9])
    f['close'] = db.cnt(db.h.q[r][db.h.kind[r]==10])
    v = db.v
    r = v.until(t)
    f['acc'] = db.cnt(v.q[r][v.kind[r]==1])
    active = v.kind[r]==8
    f['bountylast'] = last(v.q[r][active], t-v.d[r][active])
    angle = (t-day('2010-01-01'))*2*np.pi/365.25
    f['stamp'] = np.full(db.n,t)
    f['sin'] = np.full(db.n,np.sin(angle))
    f['cos'] = np.full(db.n,np.cos(angle))
    # Computational screen based solely on the past. Very sparse histories
    # will get the default (median zero) prediction.
    keep = (age>0) & ((f['usilent']>=1) | (f['qtotal']+f['atotal']>=5) |
                      (f['age']<=14) | (f['bountylast']<=14) | (f['q0']>=1))
    idx = np.flatnonzero(keep)
    out = pd.DataFrame({k:v[idx].astype('float32') for k,v in f.items()})
    out['id'] = db.qpost[idx]
    return out
