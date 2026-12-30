"""Annual risk sets, trial-level labels, and past-performance covariates."""
import numpy as np
import pandas as pd
from data import DY

FIRST = 2007


def jan(y):
    return pd.Timestamp(y,1,1)


def group_history(s, z, t, ids):
    """Rolling summaries at forecast origin t. s is sorted by start date/id."""
    obs = s.start_date <= t
    d = s.loc[obs]
    static = z.loc[obs]
    prior = d.end <= t
    report = d.report <= t
    age = (t-d.start_date).dt.days
    p = pd.DataFrame({'y':d.y.where(prior), 'reported':report.astype(float),
                      'dur':(d.report-d.start_date).dt.days.where(report),
                      'multi':(d.n>1).astype(float).where(prior),
                      'recent':(age<=730).astype(float), 'base':static.base,
                      'num':1., 'size':np.log1p(d.nfac), 'enroll':np.log1p(d.enrollment),
                      'phase3': static.p3},index=d.index)
    p['nullbase'] = (1-p['base'])*p['reported']
    p['nobase'] = 1-p['base']
    out = {}
    def add_group(name, key, full=False):
        grp = p.groupby(key,sort=False)
        a = grp.agg(tot=('num','size'), n=('y','count'), ys=('y','sum'), ms=('multi','sum'), reps=('reported','sum'),
                  med_dur=('dur','median'), bases=('base','sum'), p3s=('phase3','sum'), rec=('recent','sum'),
                  no_reps=('nullbase','sum'),no=('nobase','sum'), mn_size=('size','mean'), mn_enr=('enroll','mean'))
        a = a.reindex(key.reindex(ids))
        def put(k,x):out[name+'_'+k] = x.to_numpy(dtype=np.float32)
        put('rate',(a.ys+1.6)/(a.n+4))
        put('count',a.n)
        put('mult',(a.ms+1.6)/(a.n+4))
        put('total',a.tot)
        put('primary',(a.n+1)/(a.reps+4))
        put('med_dur',a.med_dur)
        put('base_rate',(a.bases+.5)/(a.tot+2))
        put('rec',a.rec)
        if full:
            put('report_rate',(a.reps+.5)/(a.tot+2))
            put('norep',(a.no_reps+.5)/(a.no+2))
            put('p3',a.p3s)
            put('rec_pct',a.rec/(a.tot+3))
            put('mn_size',a.mn_size)
            put('mn_enr',a.mn_enr)
            put('relative_enr',np.log1p(s.loc[ids,'enrollment'].to_numpy())-a.mn_enr)
            put('relative_dur',(t-s.loc[ids,'start_date']).dt.days.to_numpy()-a.med_dur)
    src = d.source.fillna('')
    cond = d.condition.replace('',None)
    iv = d.intervention.replace('',None)
    add_group('spon',src,True)
    add_group('spon_p',src+'_'+d.phase.fillna(''), True)
    add_group('cond',cond,True)
    add_group('interv',iv)
    add_group('sc',src+' '+cond)
    add_group('si',src+' '+iv)
    add_group('ic',iv+' '+cond)
    return pd.DataFrame(out,index=ids)


def snapshot(s, z, year, all_risk=False, seed=0):
    """One year's risk set. The only post-origin variables are training targets.

    For a supervised *training* set, subsample mainly single-site studies to
    reduce size, selecting by features alone. Retain all positives separately
    in the conditional success data, independent of this sample.
    """
    t = jan(year)
    risk = ((s.start_date <= t) & ~(s.report<=t) & (s.enrollment>0) &
            (s.enrollment_type=='Actual') & (s.nfac>0))
    target = (s.end>t) & (s.end<=t+DY)
    reporting = (s.report>t) & (s.report<=t+DY)
    if all_risk:
        idx = s.index[risk]
        training = risk
    else:
        rng = np.random.default_rng(seed+year)
        prob = np.select([(s.nfac>=10)|s.baseline_population.notna(),s.nfac>=3], [1,.5], default=.12)
        training = risk & (rng.random(len(s))<prob)
        idx = s.index[training | (reporting & (s.start_date <= t))]
    q = s.loc[idx]
    age = (t-q.start_date).dt.days
    time = pd.DataFrame({'age':age,'year':year,
                         'age_per_patient':(age+180)/q.enrollment,
                         'recruit_per_month':z.loc[idx,'per_site']*30/(age+180),
                         'relative_age_title':age-z.loc[idx,'title_days'],
                         'relative_age_abstract':age-z.loc[idx,'abstract_days'],
                         'age_ratio_title':(age+180)/(90+z.loc[idx,'title_days']),
                         'age_ratio_abstract':(age+180)/(90+z.loc[idx,'abstract_days'])},index=idx)
    h = group_history(s,z,t,idx)
    f = pd.concat([time.astype('float32'),h],axis=1)
    f['for_event'] = training.loc[idx].astype('int8')
    f['event'] = target.loc[idx].astype('int8') if not all_risk else -1
    f["reporting"] = reporting.loc[idx].astype("int8") if not all_risk else -1
    f['y'] = q.y.where(target.loc[idx]) if not all_risk else np.nan
    return f
