"""Session histories for visitors, normalized click propensities, contextual ad traffic."""
from common import *
D=Data('avito')
C=pl.col
U='UserID';A='AdID'; H='HistCTR'; K='IsClick'; L='LocationID'; G='CategoryID'
DAY=pd.Timedelta('1d')
ORIGIN=pd.Timestamp('2015-04-25')
CUT=(D.cut-ORIGIN).days

def timecols(col):
    d=(C(col)-ORIGIN).dt.total_seconds()/86400
    return [d.alias('t'),(d-1e-8).floor().cast(pl.Int16).alias('day'),C(col).dt.hour().alias('hour'),(C(col).dt.weekday()>=6).cast(pl.Int8).alias('weekend')]

def session(df):
    # Sorted by user then by time; a new session starts after 30 minutes idle.
    # Make the last item in a same-second burst deterministic too.
    tie=['SearchID'] if 'SearchID' in df.columns else [A,'IPID']
    df=df.filter(C(U).is_not_null()).sort([U,'t',*tie])
    gap=pl.when(C(U)==C(U).shift()).then((C('t')-C('t').shift())*86400).otherwise(9999999)
    return df.with_columns(gap.alias('gap')).with_columns((C('gap')>1800).cast(pl.Int32).cum_sum().alias('sid'),(C('gap')<=15).cast(pl.Int8).alias('rapid'),pl.when(C('gap')<1800).then(C('gap')).otherwise(0).alias('dwell'))

def read():
    global people,adinfo,search,clicks,visit,phone
    people=D.scan('UserInfo').collect().sort(U)
    cols=people.columns[1:]
    people=people.with_columns([pl.len().over(c).alias(c+'Freq') for c in cols]+[pl.len().over('UserDeviceID','UserAgentOSID','UserAgentFamilyID').alias('deviceF')])
    for c,values in [('UserAgentFamilyID',[25,64,62,85,15,9,7,63]),('UserAgentOSID',[20,7,35,30,15]),('UserDeviceID',[2014,2019])]:
        people=people.with_columns([(C(c)==i).cast(pl.Int8).alias(c+str(i)) for i in values])
    people=people.drop('UserAgentID')
    ads=D.scan('AdsInfo').select(A,G,L,'Price','Title','IsContext').collect().sort(A)
    adinfo=ads.filter(C('IsContext')==1).drop('IsContext',L).with_columns([
        pl.len().over('Title').alias('sameTitle'),pl.len().over(G).alias('sameCat'),pl.len().over(G,'Price').alias('samePrice'),
        C('Title').str.len_chars().alias('tlen'),C('Title').str.count_matches(' ').alias('nwords'),
        C('Title').str.contains(r'\d').cast(pl.Int8).alias('digit'), C('Title').str.contains('!').cast(pl.Int8).alias('excl'),
        C('Title').str.count_matches('[A-ZА-Я]').alias('upper'),C('Title').str.contains(r'[A-Za-z]').cast(pl.Int8).alias('latin'),
    ]).drop('Title')
    ads=ads.select(A,G,L,'Price').with_columns((C('Price')+1).log().alias('pr'),(C('Price')/C('Price').median().over(G).clip(1,1e9)).clip(0,100).alias('relprice')).drop('Price')
    search=D.scan('SearchInfo','SearchDate').with_columns(timecols('SearchDate')).with_columns(
        C('SearchQuery').str.len_chars().fill_null(0).alias('qlen'),C('SearchQuery').is_not_null().cast(pl.Int8).alias('hasq'),
        C('SearchQuery').hash(seed=SEED).alias('qid')).drop('SearchQuery','SearchDate').collect()
    cs=D.scan('SearchStream','SearchDate').select('SearchID',A,'Position','ObjectType',H,K).collect()
    ads3=cs.filter(C('ObjectType')==3).drop('ObjectType').with_columns((C('Position')==1).cast(pl.Int8).alias('p1'),C(H).clip(0,.05).alias('ch'))
    clicks=ads3.join(search,on='SearchID').sort('t','SearchID','Position',A)
    search=search.join(cs.group_by('SearchID').agg([pl.len().alias('nad'),(C('ObjectType')==2).sum().alias('n2'),C(K).sum().alias('k'), C(K).count().alias('n3'),C(H).mean().alias('meanctr'),C(H).clip(0,.05).sum().alias('exp')]),on='SearchID',how='left').with_columns((C('k')>0).cast(pl.Int8).alias('anyk'))
    search=session(search)
    visit=D.scan('VisitStream','ViewDate').with_columns(timecols('ViewDate')).drop('ViewDate').collect().join(ads,on=A,how='left')
    visit=session(visit)
    phone=D.scan('PhoneRequestsStream','PhoneRequestDate').with_columns(timecols('PhoneRequestDate')).drop('PhoneRequestDate').collect()
    log('loaded',visit.shape,search.shape,clicks.shape)

def aggs(cols,func):
    return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def agg(df,key,prefix,exprs):
    g=df.group_by(key).agg(exprs)
    return g.rename({c:prefix+c for c in g.columns if c!=key})

def hist(df,T,prefix):
    vs=prefix=='v'
    exprs=[pl.len().alias('n'),(T-C('t').max()).alias('last'),(T-C('t').min()).alias('first'),(C('t').max()-C('t').min()).alias('span'),C('sid').n_unique().alias('ns'),
        *aggs('day IPID LocationID CategoryID '+('AdID' if vs else 'qid'),'n_unique'),
        *aggs('weekend hour rapid dwell','mean'),*aggs('dwell','sum'),*aggs('hour','std'),
        *[C(c).last().alias('last'+c) for c in ['CategoryID','hour','dwell']],
        ((C('day')>=T-7)&(C('day')<=T-4)).sum().alias('weeklag'),
        (C('day')==T-7).sum().alias('weekly'),(C('t')>T-1/24).sum().alias('hour1')]
    if vs:
        exprs.extend(aggs('pr relprice','mean std last')+[(C(A).n_unique()/pl.len()).alias('distinct')])
        ss=aggs('AdID','n_unique')
    else:
        exprs.extend(aggs('IsUserLoggedOn qlen hasq nad n2 n3 meanctr anyk','mean')+aggs('k n3 exp anyk','sum')+aggs('IsUserLoggedOn qlen k meanctr','last')+
        [(C('k').sum()/(C('n3').sum()+1)).alias('ctr'),(T-C('t').filter(C('k')>0).max()).alias('lastk'),C('day').filter(C('k')>0).n_unique().alias('daysk')])
        ss=aggs('k','sum')
    for w in [1,2,4,7]:
        e=C('day')>=T-w
        exprs.extend([e.sum().alias('n'+str(w)),C('day').filter(e).n_unique().alias('days'+str(w)),C('dwell').filter(e).sum().alias('dwell'+str(w))])
        if vs:exprs.append(C(A).filter(e).n_unique().alias('diff'+str(w)))
        else:exprs.extend([C('k').filter(e).sum().alias('k'+str(w)),C('exp').filter(e).sum().alias('exp'+str(w))])
    daily=df.group_by(U,'day').agg([pl.len().alias('countd'),C('t').min().alias('dt0'),C('t').max().alias('dt1'),C('sid').n_unique().alias('sessionsd'),C('dwell').sum().alias('dwelld'), *ss])
    event='AdID_n_unique' if vs else 'k_sum'
    daily=daily.with_columns(((C('dt1')-C('dt0'))*24).alias('active'),(C(event)>1).cast(pl.Int8).alias('two'),(C('countd')==1).cast(pl.Int8).alias('oned')).sort(U,'day')
    d=agg(daily,U,prefix+'d',aggs('countd dwelld active sessionsd '+event,'mean last max')+aggs('two oned','mean sum')+aggs('countd','std'))
    sess=df.group_by(U,'sid').agg([pl.len().alias('counts'),C('dwell').sum().alias('dwells'),*ss]).sort('sid')
    st=agg(sess,U,prefix+'b',aggs('counts dwells '+event,'mean last max')+[(C('counts')==1).mean().alias('bounce')])
    r=agg(df,U,prefix,exprs)
    # intent concentration: fraction in the most heavily browsed category
    cat=df.group_by(U,G).len().sort([U,'len',G])
    conc=agg(cat,U,prefix,[(C('len').max()/C('len').sum()).alias('concentr'),C(G).last().alias('topcat')])
    return r.join(d,on=U).join(st,on=U).join(conc,on=U)

def userfeat(T):
    v=visit.filter(C('day')<T)
    s=search.filter(C('day')<T)
    p=phone.filter(C('day')<T)
    h=clicks.filter(C('day')<T)
    z=people
    for w in [hist(v,T,'v'),hist(s,T,'s'),agg(p,U,'p',[pl.len().alias('n'),(T-C('t').max()).alias('last'),*aggs('AdID day','n_unique'),(C('day')>=T-4).sum().alias('n4')]),
              agg(h,U,'h',aggs('p1 ch HistCTR','mean std max')+aggs('AdID','n_unique')+[C(A).filter(C(K)>0).n_unique().alias('ndist'),(C(A).n_unique()/pl.len()).alias('dist')])]:
        z=z.join(w,on=U,how='left')
    # ratio features shrink sparse empirical rates. Intensity per active day
    # matters in addition to intensity per calendar day.
    ratios=[('vn','sn'),('sn','vn'),('pn','vn'),('pn','sn'),('vn4','sn4'),('sday_n_unique','vday_n_unique'),('sk_sum','sexp_sum'),('sk_sum','vn'),('sk_sum','sn'),('sns','vns'),('sdwell_sum','vdwell_sum'),('sk_sum','sday_n_unique'),('sk4','sn4'),('sk4','sexp4')]
    for q in ['v','s']:
        ratios.extend([(q+a,q+b) for a,b in [('n1','n'),('n4','n'),('dwell4','dwell_sum'),('IPID_n_unique','day_n_unique'),('n','first'),('day_n_unique','first'),('CategoryID_n_unique','n'),('last','first'),('ns','first')]])
    z=z.with_columns([(C(a).fill_null(0)/(C(b).fill_null(0)+1)).alias(a+'per'+b) for a,b in ratios]+[(C('vlast')-C('slast')).alias('delta'),(C('vfirst')-C('sfirst')).alias('deltastart'),(C('stopcat')==C('vtopcat')).cast(pl.Int8).alias('match'),((C('sk_sum')+.55)/(C('sexp_sum')+.9)).alias('smoothk')])
    from avitox import extra_visitors
    basic=extra_visitors(z,v,s,h,p,T).sort(U).drop(U).cast(pl.Float32)
    import avplus
    more=avplus.make(D,v,s,h,T)
    return basic.hstack(more).to_numpy(),basic.width

def adfeat(T):
    h=clicks.filter(C('day')<T)
    z=adinfo
    e=[pl.len().alias('n'),(T-C('t').max()).alias('last'),(T-C('t').min()).alias('first'),
        *aggs('day UserID IPID LocationID CategoryID HistCTR qid','n_unique'),
        *aggs('p1 ch HistCTR hour weekend IsUserLoggedOn hasq qlen IsClick','mean'),
        *aggs('ch HistCTR hour','std'),*aggs('HistCTR','max median min last'),*aggs('IsClick','sum'),
        (C(H)<1e-4).mean().alias('zero'),(C(H)>.03).mean().alias('large'),
        C(H).filter(C('p1')==1).mean().alias('topctr'),C(H).filter(C('p1')==0).mean().alias('botctr'),
        (C(U).n_unique()/pl.len()).alias('uniq'),(C(H).n_unique()/pl.len()).alias('diversity'),
        ((C(K).sum()+2+C('ch').sum())/(300+2*pl.len())).alias('smooth'),
        (pl.len()/C('day').n_unique()).alias('rate')]
    for w in [1,2,3,4,6,8]:
        mask=C('day')>=T-w
        e.extend([mask.sum().alias('n'+str(w)),mask.mean().alias('rat'+str(w)),C(U).filter(mask).n_unique().alias('people'+str(w))])
        if w in [1,2,4]: e.extend([C(c).filter(mask).mean().alias(c+str(w)) for c in [H,'ch','p1',K]])
    for w in range(1,8):e.append((C('day')==T-w).sum().alias('lag'+str(w)))
    d=h.group_by(A,'day').agg(pl.len().alias('cnt'),C('ch').mean().alias('chd'),C(K).sum().alias('kd'),C(U).n_unique().alias('ud'),C('t').max().alias('dmax'),C('t').min().alias('dmin')).sort(A,'day')
    d=d.with_columns((C('dmax')-C('dmin')).alias('dur'))
    for f in [agg(h,A,'',e),agg(d,A,'daily',aggs('cnt chd kd ud dur','last max mean std')+aggs('cnt ud','median min'))]:z=z.join(f,on=A,how='left')
    z=z.with_columns((C('n2')/(C('n4')+1)).alias('rel2'),(C('n1')/(C('n3')+1)).alias('rel1'),(C('n4')/(C('n8')+1)).alias('rel4'),(C('dailycnt_std')/(C('dailycnt_mean')+1)).alias('cv'),(C('n4')*C('ch_mean')).alias('expected'),(C('n')/(C('first')+1)).alias('freq'))
    from avitox import extra_ads
    z=extra_ads(z,h,T)
    base=pd.DataFrame(z.drop(A).cast(pl.Float32).to_numpy(),columns=z.columns[1:],index=z[A].to_numpy())
    import adctx
    return base.join(adctx.build(D,h,T))

def targets(T,delta):
    def future(df):return df.filter((C('day')>=T)&(C('day')<T+delta))
    v=future(visit).group_by(U).agg((C(A).drop_nulls().n_unique()>1).alias('y'))
    s=future(search).group_by(U).agg((C('k').sum()>1).alias('y'))
    a=future(clicks).drop_nulls([A]).group_by(A).agg(C(K).mean().alias('y')).filter(C('y')>0)
    return [b.sort(q).to_pandas().set_index(q).y for b,q in [(v,U),(s,U),(a,A)]]

def make():
    read()
    X=[[] for _ in range(3)];Y=[[] for _ in range(3)];Z=[]
    for t in list(range(2,CUT-1))+[CUT]:
        log('snapshot',t)
        ux,base_dim=userfeat(t)
        ax=adfeat(t) if t==CUT or t<=CUT-4 else None
        if t==CUT:
            Z=[ux,ux,ax]
            break
        durations=[4] if t<=CUT-4 else [CUT-t]
        for dt in durations:
            for i,y in enumerate(targets(t,dt)):
                if i==2 and dt<4:continue
                X[i].append(ux[y.index.values] if i<2 else ax.loc[y.index])
                Y[i].append(pd.DataFrame(dict(y=y.astype(float).to_numpy(),day=t,dt=dt)))
    for i,task in enumerate(['user-visits','user-clicks','ad-ctr']):
        x=np.concatenate(X[i]) if i<2 else pd.concat(X[i],ignore_index=True)
        y=pd.concat(Y[i],ignore_index=True)
        fit(task,x,y,Z[i],base_dim)

def fit(task,x,y,z,base_dim):
    reg=task=='ad-ctr'
    log('train',task,x.shape)
    predindex=D.query(task)[A if reg else U].to_numpy(dtype=int)
    # Predict for all database entities and only then gather the outputs.
    loc=(z.index if reg else pd.Index(people[U].to_numpy())).get_indexer(predindex)
    def extract(p):return np.where(loc>=0,p[loc],.03)
    if VAL:
        target=D.labels(task,'val').num_click.astype(float)
    from tfm import pfn, filter_features, kumo
    if reg:
        # Forecast in log-CTR. Rare large values, often based on a single
        # click, would dominate a least squares loss on the raw target.
        logy=np.log(y.y.to_numpy())
        def trees(xx,zz):
            c=[]
            for i,d in enumerate([4,5,6,5]):
                c.append(np.exp(cat(xx,logy,zz,True,iterations=195,depth=d,learning_rate=.057,
                            loss_function='RMSE' if i!=3 else 'MAE',seed=i,show=i==1)))
            l=np.exp(lgb(xx,logy,zz,True,objective='regression',num_leaves=18,n_estimators=115,min_child_samples=80))
            return np.mean(c,axis=0)*.62+.38*l
        width=x.columns.get_loc('extraLocationID')
        base=trees(x.iloc[:,:width],z.iloc[:,:width])
        enhanced=trees(x,z)
        cols=filter_features(x,logy,100,True)
        k=np.exp(kumo(x[cols],logy,z[cols],True,n=4))
        t=np.exp(pfn(x[cols],logy,z[cols],True,n=4,mode='mean'))
        preds=[base,enhanced,k,t]
        pp=np.average(preds,axis=0,weights=[.24,.41,.08,.27]).clip(0,1)
    else:
        # All full-width label windows plus a model which also sees the
        # most recent, shorter labels. These straddle changes in traffic.
        preds=[]
        for full in [True,False]:
            sel=(y.dt==4).to_numpy() if full else np.ones(len(y),bool)
            xx=x[sel];yy=y.y.to_numpy()[sel]
            c=[]
            for i,(depth,n,rate) in enumerate([(5,160,.060),(4,245,.052),(6,115,.060),(4,165,.066),(5,175,.056)]):
                # Short sessions and repeat views are important; diversify
                # by also fitting two members without these extra features.
                width=xx.shape[1] if i<3 else base_dim
                c.append(cat(xx[:,:width],yy,z[:,:width],seed=i,iterations=n,learning_rate=rate,depth=depth,
                      l2_leaf_reg=10 if i%2 else 6,random_strength=1.35))
            preds.append(np.average(c,axis=0,weights=[.25,.25,.20,.15,.15]))
        pp=.61*preds[0]+.39*preds[1]
        if task=='user-clicks':
            x=x[:,:base_dim];z=z[:,:base_dim]
            # Complement the trees with a compact in-context classifier
            # trained on a fixed sample of the full-horizon examples.
            sel=(y.dt==4).to_numpy()
            xx=x[sel];yy=y.y.to_numpy()[sel].astype(int)
            cols=filter_features(pd.DataFrame(xx),yy,60).to_numpy()
            ix=np.random.default_rng(SEED+15).choice(len(xx),20000,replace=False)
            t=pfn(xx[ix][:,cols],yy[ix],z[:,cols],n=5,seed=4,cache=True)
            preds.append(t); pp=.81*pp+.19*t
            # A second, larger training context including the newest labels.
            # This improved the blend on both temporal splits.
            yy=y.y.to_numpy().astype(int)
            cols=filter_features(pd.DataFrame(x),yy,92).to_numpy()
            ix=np.random.default_rng(SEED+31).choice(len(x),46000,replace=False)
            k=kumo(x[ix][:,cols],yy[ix],z[:,cols],n=6)
            preds.append(k); pp=.72*pp+.28*k
            # Newly observed searchers can arrive in a surge of very short
            # sessions. Adapt the cold-start odds to the most recent *observed*
            # two days if their traffic and conversion have shifted sharply.
            # No statistics of the query table enter this calculation.
            def cold_stats(end):
                prior=search.filter(C('day')<end-2).select(U).unique()
                r=search.filter(C('day').is_between(end-2,end-1)).group_by(U).agg((C('k').sum()>1).alias('y'))
                new=r.join(prior,on=U,how='anti');old=r.join(prior,on=U,how='semi')
                odds=lambda d:logit((d['y'].sum()+1)/(len(d)+2))
                return len(new),odds(new)-odds(old)
            n0,delta0=cold_stats(CUT)
            n,delta=np.mean([cold_stats(CUT-i) for i in [3,5,7]],axis=0)
            if n0>n*1.6:
                cold=~np.isin(np.arange(len(z)),search[U].unique().to_numpy())
                pp=expit(logit(pp.clip(1e-7,1-1e-7))+cold*.63*np.clip(delta0-delta,-.65,.25))
    if VAL:log('scores',[(mae if reg else auc)(target,extract(p)) for p in preds])
    D.output(task,extract(pp),reg)

if __name__=='__main__':make()
