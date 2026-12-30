"""Season and audience-adjusted demand features."""
import numpy as np
import datetime as dt
from data import to_date, to_day
from context import reduction


def exposure_features(aux, t, groups, year):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    N = aux['cnt']
    n = len(N)
    ok = N > 0
    A = age[aux['start']]
    y = to_date(t).year
    F = {}
    F['year_ahead'] = np.where(year > 1900, (year - y)*365 - (to_date(t) - dt.date(y, 1, 1)).days, -40000)
    F['year_launch'] = np.where(year > 1900, F['year_ahead'] + A, -40000)
    m = (age + 180 < A[p])
    vv = v > 0
    # Compare historical exposure for titles in the same genre and broad product market.
    # The clock for the recent market is calibrated against trailing activity.
    cat = groups['cat'].to_numpy()
    author = groups['author'].to_numpy()
    ncat = int(cat.max()) + 1
    dtz = t + 1
    idx = age + dtz*cat[p]
    count = np.bincount(idx, weights=.15 + .85*m, minlength=dtz*ncat).reshape(-1, dtz)
    total = count.sum(0, keepdims=True)
    scale = (count[:, :180].sum(1, keepdims=True)/180 + .05)
    hist = (count + total*.001)/(scale + total[:, :180].mean()*.001)
    centered = hist/np.maximum(.05, total/total[:, :180].mean())
    # Three completed comparison years. Share shift, not raw growth of the marketplace.
    windows = []
    for i in [365, 730, 1095]:
        obs = centered[:, i - 90:i + 1].mean(1)
        typical = centered[:, i - 227:i + 138].mean(1)
        windows.append(np.clip(obs/np.maximum(.05, typical), .4, 2.0))
    F['season_index'] = future = ((3*windows[0] + 2*windows[1] + windows[2] + 2)/8)[cat]
    F['season_recent'] = centered[:, :91].mean(1)[cat]
    F['season_relative'] = future/(F['season_recent'] + .01)
    F['hist_level'] = centered[:, 182:547].mean(1)[cat]
    F['hist_change'] = centered[:, :45].mean(1)[cat]/(centered[:, 91:273].mean(1)[cat] + .01)
    for w in [120, 400]:
        steps = np.arange(dtz)
        decay = np.exp(-steps/w)
        power = 1/(steps + 18.)
        raw = sm(decay.astype('f')[age])
        weighted = sm((decay/(1. + .0*steps)).astype('f')[age]*(.65 + .35*v))
        denom = (hist*decay).cumsum(1)[cat, A]
        dn = np.stack([np.convolve(x*decay, power)[:dtz] for x in hist])[cat, A]
        upcoming = np.log1p(91./(A + 18))
        F[f'gen_rate{w}'] = (raw + .4)/(denom + 25)
        F[f'gen_power{w}'] = (raw + .4)/(dn + 10*power[A])*upcoming
        F[f'gen_future{w}'] = F[f'gen_power{w}']*future
        F[f'gen_verify{w}'] = (weighted + .4)/(dn + 10*power[A])*upcoming*future
    # Count distinct sales occasions, separating the initial launch and review bursts.
    orig = np.where(ok, A, t + 1)
    since = A[p] - age
    revday = age.copy()
    gap = np.diff(d, prepend=0)
    gap[aux['start']] = 5000
    last = np.empty_like(d)
    last[:-1] = gap[1:]
    last[-1] = 5000
    # time concentrated in particular sales channels
    A_v = np.maximum.reduceat(np.where(vv, age, -1), aux['start'])
    late = age + 14 < A_v[p]
    mass = sm(v)
    e1 = sm(age < 91)
    e2 = sm(age < 365)
    for w in [30, 91, 365]:
        F[f'nat_{w}'] = sm((age < w) & late & vv)
        F[f'verif_noarc{w}'] = sm((age < w) & vv & (aux['arc'] == 0))
        F[f'fresh_{w}'] = sm((age < w) & (since >= 28))
        F[f'burst_{w}'] = sm((age < w) & ((gap <= 5) | (last <= 5)))/np.maximum(1, sm(age < w))
    # Marketplace transitions. Observe counts and coverage either side of major shifts in mature book volumes.
    for yearstr in ['2012-09-01', '2014-07-01']:
        y0 = to_day(yearstr)
        key = yearstr[:4]
        old = sm(d < y0)
        new = N - old
        F['pre'+key] = old
        F['post'+key] = new
        F['post_share'+key] = new/np.maximum(N, 1)
        F['age_since'+key] = t - y0 - A
        F['post_rate'+key] = (new + .5)/np.maximum(np.minimum(A, t - y0) + 30, 30)
        F['post_v'+key] = (sm((d >= y0) & vv) + .5)/(new + 1)
    # Relative launch date in the same imprint cohort
    for w in [8, 36]:
        dates = np.where(ok, A, -365)
        arr = np.lib.stride_tricks.sliding_window_view(np.pad(dates, w, mode='edge'), 2*w + 1)
        med = np.median(arr, axis=1)
        F['neighbor_date'+str(w)] = med
        F['neighbor_era'+str(w)] = A - med
        F['neighbor_same'+str(w)] = (np.abs(arr - A[:, None]) < 180).mean(1)
        F['neighbor_adv'+str(w)] = (arr > A[:, None]).mean(1)
    return F


def readership_features(aux, t, groups, un):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    N = aux['cnt']
    n = len(N)
    ok = N > 0
    A = age[aux['start']]
    F = {}
    ix = aux['start']
    end = aux['end']
    sub = age < 91
    q = np.maximum(sm(sub), 1)
    den = np.maximum(N, 1)
    def add(name, x, recent=True):
        F['read_'+name] = sm(x)/den
        if recent:
            F['read_'+name + '91'] = sm(x*sub)/q
    # Customer-specific purchase concentration and latent reach from their other titles
    uc = np.bincount(u, minlength=un).astype('f')
    nuc = uc[u]
    
    pmin = np.full(un, n, 'i')
    np.minimum.at(pmin, u, p)
    pmax = np.full(un, -1, 'i')
    np.maximum.at(pmax, u, p)
    add('primary', pmin[u] == p)
    add('late', pmax[u] == p)
    add('span', np.log1p(pmax[u] - pmin[u]))
    add('earliest', pmin[u].astype('f'))
    add('range', (p - pmin[u])/(pmax[u] - pmin[u] + 1))
    oldest = np.full(un, 0, 'i')
    np.maximum.at(oldest, u, A[p])
    add('oldest', oldest[u] == A[p])
    # Position of each reader in the readership of the item, by how much they predate its popularity.
    rank = np.arange(len(p)) - ix[p]
    pre = rank/den[p]
    after = den[p] - rank - 1
    fast = (A[p] - age) < 60
    def neighbor(name, x, prior=0, recent=True):
        x = x.astype('f')
        sx = np.bincount(u, weights=x, minlength=un).astype('f')
        z = (sx[u] - x + prior)/nuc
        add(name, z, recent)
    neighbor('position', pre, .5)
    neighbor('prior', np.log1p(rank), 3)
    neighbor('follows', np.log1p(after), 3)
    neighbor('follower', after <= 1, .2)
    neighbor('early', fast, .3)
    neighbor('earlyv', fast*v, .15)
    neighbor('app', aux['stars'], .2)
    neighbor('format', aux['format'], .1, False)
    neighbor('gift', aux['gift'], .05, False)
    neighbor('daydiff', np.log1p(A[p] - age), 5, False)
    # Other books this reader purchased that were high- or low-activity in the most recent quarter
    nnow = sm(sub)
    npast = sm((age >= 91) & (age < 456))
    growth = (np.log1p(nnow) - np.log1p(.25*npast))
    neighbor('growth', growth[p])
    neighbor('sales', np.log1p(nnow)[p], 1)
    thresh = np.maximum(0, (den[p] - rank - 1))
    add('only', nuc == 1, False)
    # Degree and coverage for the leading market cohort, conditional on its presence
    top = np.maximum.reduceat(u, ix)
    delta = top[p] - u
    cluster = (delta <= 1000) & (np.abs(pmin[u] - p) < 2048)
    add('clust', cluster)
    add('clust1', cluster & (nuc == 1))
    add('near', np.abs(pmin[u] - p) < 256)
    add('inactive', ((pmax[u] - pmin[u]) < 2048) & (nuc > 1))
    F['cohort_age'] = np.maximum.reduceat(np.where(cluster, age, -1), ix)
    F['cohort_recent'] = np.minimum.reduceat(np.where(cluster, age, t + 1), ix)
    F['cohort_degree'] = sm(cluster)/np.maximum(den, 5)
    F['cohort_close'] = np.abs(pmin[top] - np.arange(n))
    F['cohort_idmean'] = sm((np.log1p(delta)).astype('f'))/den
    return F
