"""Browser and peer priors, availability and day-of-week features."""
import numpy as np
import pandas as pd


def static(users):
    out = users.drop(columns='UserID').copy()
    for c in out.columns:
        out['freq_'+c] = out[c].map(out[c].value_counts())
        if c in ['family','osid']:
            for val in out[c].value_counts().head(9).index:
                out[c+str(val)] = (out[c]==val).astype(np.int32)
    return out.astype(np.float32)


def group_features(x, users):
    """Priors from behavior of other profiles with the same browser, category
    or location. Compute them at each snapshot from the database, not the
    task cohort. Use shrinkage for the smaller groups.
    """
    m = (x.v.values>0).astype(np.float64)
    rates = {}
    for c in ['d_fone','d_log','m_log','time_d','a','d_first_n','sfrac','m_fone']:
        val = x[c].to_numpy(dtype=float)
        if c in ['time_d','a','d_first_n']:
            val = np.log1p(np.maximum(val,0))
        if 'fone' in c:
            val = -val
        vals = val[m>0]
        rates[c] = ((val-vals.mean())/max(vals.std(),1e-8)).clip(-4,4)
    rates['pace'] = .4*rates['d_first_n']+.2*rates['time_d']+.2*rates['a']+.2*rates['d_fone']
    rates['depth'] = .3*rates['d_log']+.30*rates['d_fone']+.2*rates['m_log']+.2*rates['m_fone']
    metrics = ['pace','depth','sfrac']
    out = {}

    def group(key,g,alpha,base=None):
        g = np.asarray(g,dtype=np.int32)+1
        n = np.bincount(g,weights=m)[g]-m
        for c in metrics:
            v = rates[c]*m
            adj = 0 if base is None else base[c]
            out[key+'_'+c] = (np.bincount(g,weights=v)[g]-v+alpha*adj)/(n+alpha)
        return {c:out[key+'_'+c] for c in metrics}

    fam = group('family',users.family,250)
    os = group('os',users.osid,550)
    fam_os = group('fam_os',100*users.family+users.osid+102,280,
                   {c:fam[c]+.55*os[c] for c in metrics})
    ua = group('agent',users.ua,105,fam_os)
    # Cold-start UA-level browsing intensity in logit units.
    out['agent_prior'] = 1.28*ua['pace']+.70*ua['depth']
    group('ct',x.cat_mode,110)
    group('parent',x.par_mode,220)
    group('region',x.reg_mode,230)
    group('city',x.loc_mode,130)
    group('ct_last',x.c_last,110)
    group('ct_s',x.s_best,100)
    return pd.DataFrame(out,dtype=np.float32)


def off(d):
    # Day zero is a Saturday. Include Russia's May 1-4 and May 9-11 breaks.
    return int(d%7<=1 or 6<=d<=9 or 14<=d<=16)


def calendar(x, day, names, cut, horizon=4):
    out = {}
    days = np.arange(cut)
    hol = np.array([off(d) for d in days],np.float32)
    future = np.array([off(cut+d) for d in range(horizon)])

    def arr(key):
        return np.ascontiguousarray(day[:,:cut,names.index(key)])

    v, s, a, novel, duration = map(arr,['day_v','day_s','day_a','new','day_dur'])
    vd = (v>0).astype('f')
    sd = (s>0).astype('f')
    one = (a==1).astype('f')
    lg = np.log(a.clip(1))
    inv = vd/a.clip(1)
    D = vd.sum(1)
    total = v.sum(1)
    freq = (D+1.6)/(cut+4.)
    weekend = vd@hol
    work = D-weekend
    offn = hol.sum()
    wn = cut-offn
    ratio = (weekend+.55)/(D+1.1)
    wfreq = (work+freq*2)/(wn+2)
    hfreq = (weekend+freq*2)/(offn+2)
    perday = (wfreq*(1-future.mean())+hfreq*future.mean())
    out['wfreq'] = wfreq
    out['hfreq'] = hfreq
    out['relative'] = perday/freq
    out['match'] = ratio*future.mean()+(1-ratio)*(1-future.mean())

    # Beta-smoothed day model for a single visit conditional on an active window.
    p1 = (one.sum(1)+.72)/(D+4.)
    p2 = ((inv.sum(1)+1.2)/(D+4.))**1.25
    p = perday.clip(.005,.995)
    mass = horizon*p*(1-p)**(horizon-1)/(1-(1-p)**horizon)
    out['adjsingle'] = mass*p1
    out['adjinv'] = mass*p2
    out['adjpos'] = mass
    out['adjdeep'] = mass*np.exp(-(lg.sum(1)+3.6)/(D+2.))

    # Downweight history from days different in character from the prediction period.
    weights = hol*(.15+future.mean())/(offn+1.)+(1-hol)*(.15+1-future.mean())/(wn+1.)
    weights = np.asarray(weights/weights.sum()*cut,dtype=np.float32)
    for name,signal in [('n',v),('a',a),('s',s),('d',vd),('one',one),('lg',lg),
                        ('pos',vd-one),('time',duration),('sd',sd),('new',novel)]:
        tw = signal@weights
        out['align_'+name] = tw
        out['norm_'+name] = tw/(cut+2.)
        out['rate_'+name] = tw/(vd@weights+.5)

    # Normalized exposure, decayed history and matching weekdays.
    prior = dict(v=30.,a=25.,s=12.,p=1.,d=1.8,sd=1.,short=25.,dur=1200.,
                 sessions=3.,time=2000.,a_eff=20.)
    for c in ['v','s','a']:
        out['exp_'+c] = (x[c].values+.5*prior[c])/(cut+2)
    w = np.asarray(np.power(.72,cut-1-days),np.float32)
    for key,z in [('new',novel),('one',one),('inv',inv),('lg',lg)]:
        out['exp_'+key] = z@w
    same = np.asarray(np.isin((days-cut)%7,np.arange(horizon)),np.float32)
    for key,z in [('v',v),('s',s),('a',a),('new',novel),('one',one),('inv',inv),('lg',lg)]:
        out['week_'+key] = z@same

    run = np.zeros(len(v),np.float32)
    mx = run
    for k in range(cut):
        run = (run+1)*vd[:,k]
        mx = np.maximum(mx,run)
    out['main_streak'] = run
    out['main_long'] = mx
    out['main_back'] = (vd[:,1:]*vd[:,:-1]).sum(1)/(D+.5)
    out['novel_frac'] = novel.sum(1)/(total+.2)
    out['novel_cnt'] = novel.sum(1)
    out['novel_d'] = novel.sum(1)/(D+.2)
    out['fzero'] = ((novel==0)*vd).sum(1)/(D+.2)
    out['one_old'] = ((novel==0)*one).sum(1)/(D+.5)
    out['visit_only'] = (vd*(1-sd)).sum(1)
    out['search_only'] = (sd*(1-vd)).sum(1)
    out['age_day_frac'] = (D+1)/(np.maximum(cut-np.argmax(vd,axis=1),1)+1.)
    for c,offset in prior.items():
        if c not in ('v','s','a'):
            out['exp_'+c] = (x[c].values+.5*offset)/(cut+2)
        out['int_'+c] = (x[c].values+.5*offset)/(np.minimum(x.fv.values/86400+1,cut)+2)
    return pd.DataFrame(out,dtype=np.float32).add_prefix('cal_')
