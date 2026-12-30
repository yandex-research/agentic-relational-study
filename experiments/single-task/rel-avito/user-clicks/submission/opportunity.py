"""Estimate users' opportunities to click. Cross-fit within the available database,
keeping all searches of a user together. Grouped features are as-of midnight.
"""
import numpy as np
import polars as pl
from polars import col as C
import pandas as pd
import xgboost as xgb
from events import DAY
from features import agg
import time


def impression_features(db):
    # Within-day information for model B, which scores observed search activity
    # retrospectively. No next-day views/searches are used for previous days.
    return db.sql(f"""
    with ad as (
        select id,
            max(h) filter(pos=1) as h1, max(h) filter(pos=7) as h7,
            max(anum) filter(pos=1) as a1,max(anum) filter(pos=7) as a7,
            min(adgap) as adgap, max(adgap) as adgap2,
            max(price) filter(pos=1) as price1, max(price) filter(pos=7) as price7,
            max(acat) filter(pos=1) as ac1, max(acat) filter(pos=7) as ac7
        from context group by id),
    vd as (
        select distinct on (u,d,t) u,d,t,cat,parent,price,rdelay
        from visits order by u,d,t,ad,ip),
    vprev as (
        select s.id, s.t-v.t as pv_time, v.cat as pv_cat,(v.cat=s.cat)::int as pv_match,
            (v.parent=s.parent)::int as pv_pmatch, v.price as pv_price
        from sr s asof left join vd v on s.u=v.u and s.d=v.d and s.t>v.t),
    vpost as (
        select s.id, v.t-s.t as nv_time, v.cat as nv_cat,(v.cat=s.cat)::int as nv_match,
           (v.parent=s.parent)::int as nv_pmatch, (v.rdelay<=600)::int as nv_result,v.price as nv_price
        from sr s asof left join vd v on s.u=v.u and s.d=v.d and s.t<=v.t),
    ags as (
        select s.id, s.u, s.d, s.y, s.missing,
           s.cat, s.parent, s.cat_level, s.loc_level, s.login, s.qlen, s.digits, s.n, s.n1, s.n2,s.n3,
           s.orgprice, s.prmprice, s.orgtitle, s.hsum, s.hmax, s.price, s.title, s.match,
           s.fresh, s.fresh2, s.cnum, s.qnum, s.gap, s.change, s.qchange, s.seq,
           s.t%{DAY}//3600 as hour, (s.loc in (334,497))::int as bigcity,
           a.os, a.family, (a.device=2014)::int as pc,
           row_number() over w as num_day,
           lag(hsum) over w as prev_h, lag(n1) over w as prev_n,
           (lag(ad1) over w=ad1)::int as same_ad,
           (s.t-lag(s.t,4) over w) as gap4,
           (lead(s.t) over w-s.t) as ngap, (lead(s.t,4) over w-s.t) as ngap4,
           (lead(s.cat) over w=s.cat)::int as nmatch, (lead(s.ad1) over w=s.ad1)::int as nsame,
           lead(s.n1) over w as nn1, lead(s.hsum) over w as nh,
           count(*) over (partition by u,d) as nday,
           avg(n) over (partition by u,d) as nres_day,
           avg(n1) over (partition by u,d) as n1_day,
           count(distinct cat) over (partition by u,d) as cat_day,
           avg(hsum) over (partition by u,d) as h_day
        from sr s join agents a using(u) window w as(partition by u,d order by id)),
    va as (select u,d,count(*) as nv_day, countif(rdelay<300) as nr_day,
        countif(delay<300) as nvnear_day,avg(price) as vprice_day from visits group by u,d)
    select ags.*, ad.* exclude(id),vp.* exclude(id),vn.* exclude(id),
        va.* exclude(u,d) from ags join ad using(id) join vprev vp using(id)
        join vpost vn using(id) left join va using(u,d) order by id
    """).pl()


def opportunities(inputs, end, seed=0, nfold=4, verbose=False):
    ff=inputs.filter(C('d')<end)
    y=ff['y'].to_numpy()
    u=ff['u'].to_numpy()
    observed=ff['missing'].to_numpy()==0
    folds=np.random.RandomState(seed+101).randint(nfold,size=u.max()+1)[u]
    allcols=ff.columns[5:]
    after=['ngap','ngap4','nmatch','nsame','nn1','nh','nday','nres_day','n1_day','cat_day','h_day']
    before=[k for k in allcols if k not in after and not k.startswith(('nv','nr_','vprice_day'))]
    preds={}
    for key,cols in [('opp',before),('eng',allcols)]:
        start=time.time()
        x=ff.select(cols).cast(pl.Float32).to_numpy(order='c')
        p=np.zeros(len(y),dtype='float32')
        for f in range(nfold):
            val=folds==f
            train=(~val)&observed
            m=xgb.XGBClassifier(device='cuda',objective='binary:logistic',n_estimators=155,
                   max_depth=5,min_child_weight=40,learning_rate=.085,reg_lambda=4,
                   max_bin=128,n_jobs=8,subsample=.85, colsample_bytree=.82,random_state=seed+f)
            m.fit(x[train],(y[train]>0).astype('int32'))
            p[val]=m.get_booster().predict(xgb.DMatrix(x[val],nthread=8))
        if verbose:
            from sklearn.metrics import roc_auc_score
            print(key,'OOF history AUC',round(roc_auc_score(y[observed]>0,p[observed]),5),
                  'elapsed', round(time.time()-start,1), flush=True)
        preds[key]=p
    return ff.select('u','id','d').with_columns(**preds)


def add_opps(frames,opp):
    ff=frames.copy()
    ff['sr']=ff['sr'].join(opp.drop('d','u'),on='id',how='left',maintain_order='left')
    return ff


def features(s,t,z):
    a={}
    age=(t*DAY-C('t'))/DAY
    for k in ('opp','eng'):
        x=C(k)
        a[k]=x.sum()
        a[k+'rec']=(x*0.7**age).sum()
        a[k+'max']=x.max()
        a[k+'avg']=x.mean()
        a[k+'std']=x.std()
        a[k+'top']=x.top_k(10).sum()
        a[k+'y']=x.filter(C('y')>0).mean()
        a[k+'large']=(x>0.025).sum()
        a[k+'4d']=x.filter(age<=4).sum()
        a[k+'1d']=x.filter(age<=1).sum()
    b=agg(s,a).to_pandas().set_index('u')
    byday=s.group_by('u','d').agg(C('opp','eng').sum())
    d=agg(byday,{k+'daymax':C(k).max() for k in ['opp','eng']}).to_pandas().set_index('u')
    b=b.join(d).reindex(z.index).fillna(0)
    for k in ('opp','eng'):
        b[k+'_pd']=b[k]/(z.sdays+.25)
        b[k+'_pdv']=b[k]/(z.vdays+1)
        b[k+'_pa']=b[k]/(z.sage+2)
        b[k+'_rate']=(z.sy+.7)/(b[k]+.7)
        b[k+'_rate2']=(z.sy+.25)/(b[k]+.25)
        b[k+'_raterec']=(z.sye+.3)/(b[k+'rec']+.3)
        b[k+'_rate4d']=(z.sy4d+.3)/(b[k+'4d']+.3)
    b['opp_eng']=(b.eng+.3)/(b.opp+.3)
    b['opp_eng4']=(b.eng4d+.1)/(b.opp4d+.1)
    return b.astype('float32')
