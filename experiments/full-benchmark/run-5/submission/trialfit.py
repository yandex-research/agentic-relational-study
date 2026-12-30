from common import *
import gc
from tfm import pfn, filter_features, kumo

N='nct_id'; F='facility_id'; E='enrollment'

def with_time(x,duration,year):
    z=x.copy()
    age=np.maximum(0,duration)
    z['elapsed']=age
    z['followup']=(age+180)/365
    z['recent']=year
    z['recruit']=z[E]/(age+180)
    z['load']=z.per_site/(age+180)
    z['era']=np.asarray(year>=2017,dtype='float32') if isinstance(year,np.ndarray) else float(year>=2017)
    z['exposure']=z[E]*(age+180)
    return z.astype(np.float32)

def reporting_hazard(x,h):
    # Estimate the chance of a report containing a primary p-value in the
    # next year. Include as negatives studies not yet known to have ended
    # which won't report in that particular year.
    start,end=h['since'],h['ended']
    sets=[]; labels=[]
    rng=np.random.default_rng(SEED+18)
    for i in range(1,10):
        n=365*i
        eligible=(start>=n)&(end<n)&(x.nfac.notna())
        pos=eligible & (end>=n-365) & h.success.notna()
        train=eligible & (pos | (rng.random(len(x))<.17))
        sets.append(with_time(x[train],start[train]-n,h['year0'].iat[0]-i))
        labels.append(pos[train].values)
    a=pd.concat(sets,ignore_index=True); y=np.concatenate(labels)
    z=with_time(x,start,h['year0'].iat[0])
    log('hazard',a.shape,y.mean())
    p=cat(a,y,z,iterations=340,depth=7,learning_rate=.087,show=True)
    p2=lgb(a,y,z,n_estimators=260,learning_rate=.071,num_leaves=28,min_child_samples=110)
    p=(p+p2)/2
    return p*.17/(1-p*.83)

def facility_prediction(path,q,prob):
    # Weighted distribution of site results from all linked, still-open
    # protocols in the database. Facility names can map to many protocols.
    links=pl.read_parquet(path/'sites.parquet').drop_nulls().group_by(F,N).len().sort(F,N)
    ids=links[F].to_numpy(); study=links[N].to_numpy(); mult=links['len'].to_numpy()
    prob=np.asarray(prob);w=q[study]*mult
    def sums(arr):return np.bincount(ids,weights=arr,minlength=len(total))
    total=np.bincount(ids,weights=w)
    mean=sums(w*prob[study])/np.maximum(total,1e-10)
    expected=sums(q[study])
    # A conditional median is usually 0 or 1 for a site with a single
    # likely result. For several contributors, allow a central interval.
    dispersion=expected-sums(q[study]**2)/np.maximum(expected,1e-8)
    return mean,total,dispersion

def site_model(path,h,x,z,extended,rich,known,ev):
    hazard=reporting_hazard(x.drop(columns=[c for c in x if c.startswith(('te_','txt_'))]),h)
    hazard[h['ended'].values>=0]=0
    rows=known & x.nfac.notna().values
    a=z[rows]; y=h.success[rows].astype(int).values
    wt=(1+.3*np.log1p(a.nfac.values))*(1+.4*(a.recent.values>=2015))
    wt=wt/wt.mean()
    log('site outcome',a.shape)
    preds=[]
    for i,(d,n) in enumerate([(4,250),(5,175),(6,185),(4,260)]):
        pred=cat(a,y,z,weight=wt if i%2 else None,seed=i,iterations=n,learning_rate=.057,depth=d,l2_leaf_reg=6,show=i==0)
        preds.append(pred)
    p1=np.mean(preds,axis=0)
    p2=lgb(a,y,z,weight=wt,n_estimators=125,learning_rate=.044,num_leaves=13,min_child_samples=90,reg_lambda=4)
    pred=p1*.73+p2*.27
    # Independent second estimate for the studies likely to have an
    # impact at multiple sites. This selection uses only database features.
    candidates=(hazard>=.016)&(x.nfac.values>=2)
    cols=filter_features(extended[rows],y,130)
    aux=pfn(extended.loc[rows,cols],y,extended.loc[candidates,cols],n=5)
    cols=filter_features(rich[rows],y,125)
    aux2=pfn(rich.loc[rows,cols],y,rich.loc[candidates,cols],n=5)
    pred[candidates]=.42*pred[candidates]+.29*aux+.29*aux2
    mean,sumq,disp=facility_prediction(path,hazard,pred)
    scores={}
    for cutoff in [.43,.46,.48,.5,.52,.55]:
        raw=np.where(mean>cutoff,1.,0.)
        soft=np.where(np.abs(mean-cutoff)<np.minimum(disp*.065,.20),.5,raw)
        out=np.where(sumq<=1.e-10,.22,soft)
        scores[cutoff]=out
        ev(out,'site threshold '+str(cutoff))
    ev(mean,'site mean')
    return .55*scores[.48]+.26*scores[.46]+.19*scores[.5]

def outcome_model(h,z,known,ids,ev):
    a=z[known]; y=h.outcome[known].astype(int).values
    test=z.reindex(ids)
    wt=.8+.42*(a.recent.values>=2016)
    pp=[]
    for i,d in enumerate([4,5,6,5,4,6]):
        p=cat(a,y,test,weight=wt if i%2 else None,seed=i,iterations=210,learning_rate=.058,depth=d,l2_leaf_reg=5,show=i==0)
        pp.append(p)
    p1=np.mean(pp,axis=0);ev(p1,'out cat')
    p2=lgb(a,y,test,weight=wt,n_estimators=145,learning_rate=.043,num_leaves=16,min_child_samples=100,reg_lambda=5)
    ev(p2,'out lgb')
    cols=filter_features(a,y,130)
    p3=pfn(a[cols],y,test[cols],n=8,cache=True)
    ev(p3,'out tabpfn')
    pp=.23*p1+.12*p2+.65*p3
    return pp

def adverse_model(h,z,ids,ev):
    ix=h.adverse.notna() & z[E].notna()
    a=z[ix]; y=h.adverse[ix].to_numpy(dtype=float)
    test=z.reindex(ids)
    e=a[E].to_numpy().clip(1);den=test[E].fillna(1).to_numpy().clip(1)
    recent=a.recent.to_numpy()>=2017
    log('adverse',a.shape,'recent',recent.sum())
    rate=(y/e).clip(0,2.1)
    # Estimate the median rate, not the event total, spreading out
    # low but nonzero rates with a monotone arcsinh link.
    t=np.arcsinh(rate*13.)
    columns=filter_features(a,t,130,True)
    p1=kumo(a[columns[:100]],t,test[columns[:100]],reg=True,n=4)
    p1=np.sinh(p1)*den/13.
    ev(p1.clip(0),'adverse kumo')
    p2=pfn(a[columns],t,test[columns],True,n=3,seed=19,cache=True)
    p2=np.sinh(p2)*den/13.
    ev(p2.clip(0),'adverse pfn all')
    # Context selection favors well measured rates and the current reporting regime
    rng=np.random.default_rng(SEED+120)
    probs=np.clip(e/100,.18,4)**.55*np.where(recent,2.,1.)
    ixp=rng.choice(len(y),size=min(len(y),22000),p=probs/probs.sum(),replace=False)
    p3=pfn(a[columns].iloc[ixp],t[ixp],test[columns],True,n=4,seed=12,cache=True)
    p3=np.sinh(p3)*den/13.
    ev(p3.clip(0),'adverse pfn')
    out=(.55*p1+.32*p2+.13*p3).clip(0)
    # Recent reporting includes deaths and serious events. In rolling
    # validation there is a small persistent low bias for ordinary trials.
    out*=np.where(den<=2000,1.10,1.04)
    # Risk in resuscitation studies can be far higher than the sparse
    # historical examples suggest. Do not apply to prevention studies.
    acute=test.specific_reanimation.eq(1).to_numpy() & test.specific_preventive.eq(0).to_numpy()
    out=np.where(acute,np.maximum(out,.68*den),out)
    return np.clip(out,0,18000)

def train(D,path):
    if '--textexists' not in sys.argv:
        import trialtext
        trialtext.run(path)
    a=pl.read_parquet(path/'data.parquet').hstack(pl.read_parquet(path/'extra.parquet')).to_pandas().set_index(N)
    year0=D.cut.year
    h=a[['start_date','stop','outcome','success','adverse','tests']].copy()
    h['since']=(D.cut-h.start_date).dt.days
    h['ended']=(D.cut-h.stop).dt.days.fillna(-1)
    h['year0']=year0
    x=a.drop(columns=['start_date','stop','outcome','success','adverse','tests'])
    # Historical pseudo-cutoff: the start of the annual period in which a
    # completed study reported. At inference use only elapsed time to cutoff.
    gap=(h.ended//365+1).to_numpy()
    z=with_time(x,h.since-gap*365,year0-gap)
    known=h.outcome.notna().to_numpy()
    import trialplus
    extended=pd.concat([z,trialplus.extract(D,path,x,h)],axis=1)
    # Always score this fixed population. No model or transformer sees
    # the composition, order or size of the query list.
    pending=h.index[h.stop.isna()].to_numpy()
    import protocol
    kernels=protocol.fit(path,extended,h,known,h.stop.isna().to_numpy())
    rich=pd.concat([extended,kernels],axis=1)
    gc.collect()
    protocol.torch.cuda.empty_cache()
    for task in ['study-outcome','study-adverse','site-success']:
        if '--task' in sys.argv and task!=sys.argv[sys.argv.index('--task')+1]:continue
        reg=task!='study-outcome'
        ids=D.query(task)[F if task=='site-success' else N].to_numpy(dtype=int)
        if VAL:truth=D.labels(task,'val').iloc[:,-1].to_numpy()
        def extract(pred):
            if task=='site-success':return np.where(ids<len(pred),pred[np.minimum(ids,len(pred)-1)],.22)
            return pd.Series(np.asarray(pred),index=pending).reindex(ids).fillna(0. if reg else .6).values
        def ev(p,msg):
            if VAL:log(msg,(mae if reg else auc)(truth,extract(p)),extract(p).mean())
        if task=='study-outcome':pred=outcome_model(h,rich,known,pending,ev)
        elif task=='study-adverse':pred=adverse_model(h,extended,pending,ev)
        else:pred=site_model(path,h,x,z,extended,rich,known,ev)
        D.output(task,extract(pred),reg)
