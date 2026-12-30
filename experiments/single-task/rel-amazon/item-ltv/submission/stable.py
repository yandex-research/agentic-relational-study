"""An exposure-normalized model of mature items, using dimensionless
trend features and a shrinkage estimator as the initial sales rate."""
import numpy as np
import polars as pl
from chrono import history_table
from rates import relative


def established(t, train=True):
    z = history_table(t, train, 'all', False)
    return z.filter((pl.col('age') >= 120) & ((pl.col('c91') >= 4)|(pl.col('c365') >= 30)))


def stable_feats(z, tr):
    z.update(relative(z, tr))
    ds = {}
    q = z['c91']
    n = z['cnt']
    d = z['age']+1
    ts, idx = np.unique(z['t'], return_inverse=True)
    ix = tr.sg[z['pid']]
    vol91 = np.array([tr.avg(t, 91) for t in ts])
    c = tr.cum
    def avg(a, b):
        return (c[ts-a]-c[ts-b])/(b-a)
    def ff(arr):
        return arr.astype('float32')[idx, ix]
    # Expected exposure of each interval in typical-quarter equivalents.
    def vol(a, b):
        return ff(avg(a, b)/vol91)*(b-a)/91
    def exposure(tau):
        return 1-np.exp(-d/tau)
    ks = [12, 25, 48, 90, 175, 350]
    def ema(tau):
        x = z[f're{tau}']
        return x*(91/(tau+.5))/exposure(tau)
    def blend(tau):
        y = np.clip(np.log(np.maximum(12, tau)/12)/np.log(2.), 0, len(ks)-1)
        rates = np.stack([ema(k) for k in ks])
        return np.sum([a*np.maximum(0, 1-np.abs(y-j)) for j, a in enumerate(rates)], axis=0)
    # For bestsellers, recent weeks are informative enough to narrow the
    # smoothing window. For thinner series use a longer effective window.
    tau = np.clip(320/((q+1)**.46), 15, 220)
    filt = blend(tau)
    slow = blend(2.4*tau)
    trend = np.log((filt+1.5)/(slow+1.5))
    base = (.42+filt)*np.exp(.35*trend.clip(-1, .35))
    ds['smooth0'] = base
    ds['p_trend'] = trend
    ds['p_n'] = np.log1p(filt)
    for K in ks:
        f = f're{K}';vv = f'vrel{K}'
        x = ema(K)
        ds[f'p_r{K}'] = np.log((x+.5)/(base+.5))
        ds[f'p_v{K}'] = (z[vv]+.25)/(z[f]+.5)
        ds[f'p_l{K}'] = x/(z['max91']+1.)
    for a, b in [(0, 7), (0, 14), (0, 28), (0, 56), (0, 91), (7, 21), (14, 42), (28, 70), (56, 112), (91, 182), (182, 365), (0, 365), (365, 730)]:
        va = 0 if a == 0 else z[f'c{a}']
        vb = z[f'c{b}']
        r = (vb-va+1)/(base*vol(a, b)+1)
        ds[f'p_{a}v{b}'] = np.log(r)
    for a, b in [(7, 28), (14, 56), (28, 91), (91, 182), (91, 365), (182, 365)]:
        expected = z[f'c{b}']*vol(0, a)/vol(0, b)
        ds[f'p_{a}dev{b}'] = (z[f'c{a}']-expected)/np.sqrt(expected+1)
    for a in [1, 3, 7, 14, 28, 91]:
        ds[f'p_crowd{a}'] = z[f'c{a}']/(q+1.)
    for k in ['peak91', 'max7r', 'max28', 'max91', 'init91', 'q3', 'q7']:
        ds['p_'+k] = (z[k]+.5)/(q+1.)
    ds['p_agerate'] = np.log((n+.5)/(base+1.)*91./d)
    ds['p_recent_age'] = np.log1p(z['qt10'])
    ds['p_peak_age'] = np.log1p(z['p7'])
    ds['p_peak_age28'] = np.log1p(z['p28'])
    ds['p_time_to_peak'] = np.log1p(d-z['p7'])
    ds['p_age'] = np.log1p(d)
    ds['p_ageadj'] = np.log1p(z['firstv'].clip(min=0))
    ds['p_auth_r'] = np.log1p(z['author_c91']/(base+.5))
    ds['p_auth_b'] = np.log1p(z['author_maxc91']/(base+.5))
    ds['p_book_r'] = np.log1p(z['author_avn']/(base+.5))
    ds['p_auth_r2'] = np.log1p(z['author_cnt']/(n+.5))
    ds['p_series'] = np.log1p(z['series_c91']/(base+.5))
    z.update({k:v.astype('float32') for k, v in ds.items()})
    return z

def stable_base(z, tr, train):
    ts, idx = np.unique(z['t'], return_inverse=True)
    ix = tr.sg[z['pid']]
    ratio = np.stack([tr.scale(tt, train)/tr.avg(tt, 91) for tt in ts]).astype('float32')
    return np.log(np.maximum(.4, z['smooth0']))+np.log(ratio[idx, ix])*(.78+.22*np.minimum(1, z['smooth0']/8))


def stable_cols(z, wide=True):
    cols = [c for c in z if c.startswith(('p_', 'seas_', 'prev_'))]
    cols += '''
        age cnt r1 qt5 qt50 qt95 rv firstv first3 firstweek5 firststar peakpct91 dmean91 dsd91 dmean28 dsd28
        days91 days4096 busy_w busy_m busy_q p91 p7r sratio spct frac365 frac91 maxfrac maxfrac28 burst
        density
        '''.split()
    cols += '''
        author_n author_active author_trend author_trend28 author_yr author_n820 series_n page fiction child
        romance novels health craft faith tech teen sf t_xmas t_diet t_guide t_color t_novel t_cal t_audio
        t_series
        '''.split()
    for k in [91, 4096]:
        fields = 'vr len star free promo rt adjr low hi short series gift movie past upop uage batch other sameauth quality ufree author hype rec wait arc kindle'.split()
        cols.extend(f+str(k) for f in fields)
    if wide:
        cols += '''
        loc64init loc64age loc64log price price_n p99 t_romance t_box near_fiction near_price titlelen
        parenlen d_times d_html desclen
        '''.split()
        cols.extend([c for c in z if c.startswith(('gr_', 'tx_', 'mail', 'rush'))])
        for k in 'vr len star free promo rt adjr short series gift movie past upop uage batch sameauth quality ufree author hype wait'.split():
            cols.append(k+'28')
    return cols
