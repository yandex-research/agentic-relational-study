"""Context of other titles in the same catalogue, category, author, or series."""
import numpy as np
from context import reduction


def moving_sum(x, w):
    p = np.pad(x, (w + 1, w)).cumsum(dtype=np.float64)
    return (p[w*2 + 1:] - p[:-w*2 - 1]).astype('f')


def catalogue_features(aux, t, groups):
    sm = reduction(aux)
    n = aux['n']
    N = aux['cnt'].astype('f')
    ok = N > 0
    age = t - aux['d']
    v = aux['v']
    r = aux['r']
    A = np.where(ok, age[aux['start']], -1).astype('f')
    R = np.where(ok, age[aux['end'] - 1], t + 1).astype('f')
    Q = sm(age < 91)
    Y = sm(age < 365)
    Q0 = sm(age < 31)
    Q2 = sm(age < 182)
    Q3 = sm(age < 273)
    Y2 = sm(age < 730)
    V = sm(v)
    Z = sm(r)
    # Match the season of the upcoming 91 days, ignoring initial release spikes.
    older = age + 120 <= A[aux['p']]
    season = sm((((age - 1)%365) >= 274) & older & (age < 1096))
    old = sm(older & (age < 1096))
    nxtyear = sm(((age > 274) & (age <= 365)))
    oldq = sm((age < 91) & older)
    oldyear = sm((age < 365) & older)
    lastyr = sm((age >= 91) & (age < 456) & older)
    E = np.exp(-np.arange(t + 1)/200).astype('f')[age]
    recent = sm(E)
    F = {}
    def by_group(k):
        g = groups[k].to_numpy()
        def agg(x):
            sx = np.bincount(g.astype(np.intp, copy=False), weights=x)[g] - x
            return np.where(g == 0, 0, sx).astype('f')
        return agg
    for k in ['author', 'series', 'book', 'genre']:
        f = by_group(k)
        cnt = f(np.ones_like(N))
        num = f(ok)
        den = np.maximum(num, 1)
        other = f(N)
        yr = f(Y)
        qr = f(Q)
        ac = f(Q > 0)
        feat = dict(n=other, any=num, yr=yr, q=qr, active=ac, per=other/den, share=(Q + 1)/(Q + qr + 2),
              rel=(Q + 1)/((qr + 1)/den + 1), launch_q=f((A < 91) & ok), launch_y=f((A < 365) & ok),
              none=cnt - num, exp=f(recent), trend=(qr + 1)/(yr + 4),
                  r=f(Z)/np.maximum(other, 1), v=f(V)/np.maximum(other, 1),
              oldq=f(oldq), oldtrend=(f(oldq) + .5)/(f(lastyr) + 2), age=f(A*ok)/den)
        if k in ['author', 'genre']:
            feat.update(q0=f(Q0), q2=f(Q2), y2=f(Y2), logpop=f(np.log1p(N))/den, logrecent=f(np.log1p(Q))/den,
                  new_frac=(cnt - num)/np.maximum(cnt, 1), vyear=f(sm(v*(age < 365)))/np.maximum(yr, 1),
                  ryear=f(sm(r*(age < 365)))/np.maximum(yr, 1), prop=ac/den, prop_year=f(Y > 0)/den,
                  pred_frac=(f(season) + 2)/(f(old) + 8), lagseason=(f(nxtyear) + 2)/(yr + 8),
                  act_trend=(ac + 1)/(f(Q2 > Q) + 1), launch30=f((A < 31) & ok),
                  launch_pop=f(Q*(A < 91)), recent_launch_rev=f(Y*(A < 365)),
                  trend30=(f(Q0) + 3)/(qr + 9), trendyr=(yr + 3)/(f(Y2) + 6), frac=(yr + 3)/(other + 5),
                  recent_churn=(f((Q2 > Q) & (Q == 0)) + 1)/(f(Q2 > Q) + 2),
                  age_rel=(A + 7)/(f(A*ok)/den + 7), yrel=(Y + 1)/((yr + 1)/den + 1))
        if k == 'author':
            # distance to most recent other launch by same author
            g = groups[k].to_numpy()
            obs = np.where(A < 0, 1e5, A)
            newest = np.full(g.max() + 1, 1e6, 'f')
            np.minimum.at(newest, g, obs)
            newest2 = np.full_like(newest, 1e6)
            np.minimum.at(newest2, g, np.where(obs > newest[g], obs, 1e5))
            oldest = np.zeros_like(newest)
            np.maximum.at(oldest, g, A)
            feat.update(newest=newest[g], newest2=newest2[g], oldest=oldest[g], lag=A - newest[g])
        F.update({k + '_'+key:x for key, x in feat.items()})
    # Item ids group by publisher, imprint, publication period and format.
    for w in [12, 64, 256]:
        def f(x):
            return moving_sum(x, w) - x
        num = f(ok)
        den = np.maximum(num, 1)
        mg = f(A*ok)/den
        local = dict(coverage=num, age=mg, agediff=A - mg, age_ratio=(A + 10)/(mg + 10),
            agestd=np.sqrt(np.maximum(0, f(A*A*ok)/den - mg*mg)),
                   launch=f((A < 91) & ok), launchyr=f((A < 365) & ok), first08=f(A > t - 365), old=f(A > t - 1095),
                   activity=f(Q > 0)/den, activityyr=f(Y > 0)/den, pop=f(np.log1p(N))/den, rec=f(np.log1p(Q))/den,
                   qfrac=(f(Q) + 1)/(f(Y) + 4), hist=(f(Y) + 1)/(f(N) + 3), acttrend=(f(Q > 0) + 1)/(f(Q2 > Q) + 1),
                   oldtrend=(f(oldq) + 1)/(f(lastyr) + 4), r=f(Z)/np.maximum(f(N), 1), v=f(V)/np.maximum(f(N), 1),
                   pred_season=(f(season) + 4)/(f(old) + 16),
                   recent_churn=(f((Q2 > Q) & (Q == 0)) + 1)/(f(Q2 > Q) + 2))
        F.update({'local'+str(w) + key:x for key, x in local.items()})
    return F
