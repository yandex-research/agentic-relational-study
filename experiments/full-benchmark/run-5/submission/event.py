"""RSVP propensities, invitation volume, local and social activity."""
from common import *
D=Data('event')
DAY=pd.Timedelta(days=1)

def load():
    u=D.db('users',time='joinedAt').set_index('user_id')
    x=u[['birthyear','timezone']].copy()
    x['gender']=u.gender.map({'male':1,'female':0})
    x['us']=u.locale.eq('en_US')*1
    x['indo']=u.locale.eq('id_ID')*1
    x['english']=u.locale.str.startswith('en_').astype(float)
    x['loc_len']=u.location.str.len()
    x['joinhr']=u.joinedAt.dt.hour
    x['wday']=u.joinedAt.dt.weekday
    f=D.scan('user_friends')
    x['friends']=f.group_by('user').len().collect().to_pandas().set_index('user')['len']
    f=f.drop_nulls().collect().to_pandas().astype('int64')
    f=f[f.user.isin(u.index) & f.friend.isin(u.index)]
    e=D.db('events',['event_id','start_time','user_id','country','city','lat','lng'],'start_time')
    a=D.scan('event_attendees','start_time')
    stats=a.group_by('event').agg(pl.len().alias('size'),pl.col('user_id').count().alias('known'),
        *[(pl.col('status')==j).sum().alias('e'+j) for j in ('yes','no','maybe','invited')]).collect().to_pandas()
    a=a.drop_nulls().collect().to_pandas().sort_values('start_time').rename(columns={'user_id':'user'})
    a=a.merge(stats,on='event',how='left').merge(e,how='left',left_on='event',right_on='event_id',suffixes=('','_r'))
    a['going']=a.status.isin(['yes','maybe'])*1
    for j in ['yes','no','maybe','invited']:a[j]=a.status.eq(j)*1
    a['ey_rate']=(a.eyes+a.emaybe-a.going)/(a['size']+5)
    a['k_rate']=a.known/a['size']
    a['hr']=a.start_time.dt.hour
    a['weekday']=a.start_time.dt.weekday
    a['usa']=a.country.eq('United States')*1
    a['indonesia']=a.country.eq('Indonesia')*1
    a['local']=a.city.notna()*1
    i=D.db('event_interest',time='timestamp')
    return u,x,f,a,e.dropna(subset=['user_id']),i

def features(t,ids):
    # group statistics computed on the database population, never on a query set
    elig=u.joinedAt<=t
    z=x[elig].copy()
    # The graph itself has no timestamp. When simulating an earlier
    # prediction date, only attach user profiles already registered by then.
    loc=u.location[elig]; language=u.locale[elig]
    z.insert(6,'loc_freq',loc.map(loc.value_counts()))
    z.insert(8,'length',language.map(language.value_counts()))
    fi=f[f.user.isin(z.index)&f.friend.isin(z.index)]
    z['inbound']=fi.friend.value_counts()
    z['outbound']=fi.user.value_counts()
    z['frat']=z.outbound/z.friends
    g=fi.join(z[['birthyear','friends','gender','timezone']],on='friend').groupby('user')
    z=z.join(g.mean().add_prefix('f_')).join(g.std().add_prefix('fs_'))
    z['friendratio']=z.friends/z.f_friends
    z['agegap']=z.birthyear-z.f_birthyear
    z['since']=(t-u.joinedAt)/DAY
    h=a[a.start_time<=t].copy()
    h['age']=(t-h.start_time)/DAY
    h['ff']=h.user.map(z.friends)
    h['off']=h.groupby('event').ff.transform('mean')
    z['nfriends']=fi.user.value_counts()
    z['nratio']=z.nfriends/z.friends
    z['hosted']=hosts[hosts.start_time<=t].user_id.value_counts()
    ki=interest[interest.timestamp<=t]
    z=z.join(ki.groupby('user').agg(interested=('interested','sum'),suggestions=('timestamp','size'),at=('timestamp','max'),direct=('invited','sum')))
    z['ago']=(t-z.pop('at'))/DAY
    past=[]
    s=['going','invited','maybe','yes','no']
    for w in [7,14,30,999]:
        hw=h[h.age<w]
        g=hw.groupby('user')
        ag=g[s].sum()
        ag['n']=g.size()
        ag['pr']=ag.going/ag.n
        ag['resp']=1-ag.invited/ag.n
        ag['inv_per_fr']=ag.invited/(z.friends+50)
        if w in (14,999):
            ag['sm']=(ag.going+.5)/(ag.n+2)
            ag['sm_inv']=(ag.invited+1.5)/(ag.n+2)
            ag['goingdaily']=g.weekday.nunique()
            ag['span']=g.age.max()-g.age.min()
        past.append(ag.add_suffix(str(w)))
    # past weeks aggregated, conditional on being in the RSVP logs
    hh=h.groupby(['user',np.floor(h.age/7)]).agg(yn=('going','sum'),inv=('invited','sum'),n=('event','size')).reset_index()
    hh['any']=hh.yn.gt(0)*1
    hh['ign']=hh.inv.gt(2)*1
    q=hh.groupby('user')
    past.extend([q[['any','ign','n','inv','yn']].mean().add_prefix('meanweek'),q[['inv','yn']].max().add_prefix('maxweek'),q.size().rename('nweeks')])
    for what in s+['all']:
        g=(h if what=='all' else h[h[what].eq(1)]).groupby('user')
        past.extend([g.age.min().rename('last'+what),g.age.max().rename('first'+what)])
        if what in ('invited','going','all'):
            past.append(g[['size','ey_rate','known','off','k_rate']].mean().add_prefix(what))
    g=h.groupby('user')
    past.extend([g[['hr','lat','lng','weekday','usa','indonesia','local','eyes','eno','emaybe']].mean().add_prefix('ev'),
                 g[['size','ey_rate','known','lat','lng']].std().add_prefix('std'),
                 g[['size','ey_rate','known']].max().add_prefix('max')])
    z=z.join(pd.concat(past,axis=1))
    z['invite_rate']=z.invited999/(z.firstall+10)
    z['go_rate']=z.going999/(z.firstall+10)
    z['weeks_rate']=z.nweeks/(z.firstall+10)
    z['n_ratio']=(z.n14.fillna(0)+1)/(z.n999+1)
    z['inv_ratio']=(z.invited14.fillna(0)+1)/(z.invited999+1)
    z['ownratio']=z.sm999/(z.alley_rate+.02)
    # friends' activity
    agg=['going30','n30','invited30','pr999','meanweekign','meanweekany']
    cf=fi.join(z[agg],on='friend').groupby('user')
    z=z.join(cf[agg].mean().add_prefix('fmean'))
    z=z.join(cf[agg[:3]].sum().add_prefix('fsum'))
    z['factive']=cf.n30.count()/cf.size()
    # Activity of other people on the same RSVP lists
    hh=h[h.age<45].join(z[agg],on='user').copy()
    for v in agg:
        p=hh.groupby('event')[v]
        hh[v]=(p.transform('sum')-hh[v])/(p.transform('count')-1).clip(lower=1)
    z=z.join(hh.groupby('user')[agg].mean().add_prefix('co'))
    import eventcontext
    more=eventcontext.more(u,z,h,ki,t)
    return pd.concat([z,more],axis=1).reindex(ids).astype('float32')

def train(full,y,test,task,weight):
    basic=[c for c in full if not c.startswith('adj:')]
    x=full[basic]; z=test[basic]
    preds=[]
    for i,(d,n,r) in enumerate([(4,200,.055),(5,175,.06),(6,170,.05),(4,160,.067),(5,230,.052),(6,165,.06)]):
        preds.append(cat(x,y,z,weight=weight if i%2 else None,seed=i,iterations=n,learning_rate=r,depth=d,l2_leaf_reg=4,random_strength=1.5,show=i==0))
    from tfm import filter_features,pfn,kumo
    cols=filter_features(x,y,60)
    recent=weight>.57
    sub=np.random.default_rng(SEED+7).choice(len(x),size=len(x)//2,replace=False)
    narrow=pfn(x[cols].loc[recent],y[recent],z[cols],n=5)
    trees=np.mean(preds,axis=0)
    if task=='going':
        wide=pfn(x.iloc[sub],y[sub],z,n=5,seed=5)
        aux=np.mean([cat(full,y,test,iterations=180,depth=d,learning_rate=.052,
                         weight=weight if d!=5 else None,seed=i) for i,d in enumerate([4,5,6])],axis=0)
        return .57*trees+.18*aux+.15*narrow+.10*wide
    # Local rates and timing relative to onboarding were particularly
    # useful for forecasting high invitation volume, less so for RSVPs.
    a=filter_features(x,y,98)
    b=filter_features(full,y,98)
    k=kumo(x[a],y,z[a],n=4)
    k2=kumo(full[b],y,test[b],n=4)
    aux=pfn(full[b].loc[recent],y[recent],test[b],n=4,cache=True)
    if VAL:log('invitation probability means',*[p.mean() for p in (trees,narrow,aux,k,k2)])
    return .12*trees+.12*narrow+.12*aux+.31*k+.33*k2

if __name__=='__main__':
    u,x,f,a,hosts,interest=load()
    log('event inputs',len(a),len(f))
    tasks=['user-attendance','user-ignore','user-repeat']
    # Extra snapshots, spaced 3-4 days apart. Each uses only the prior event logs.
    X=[];YT=[]
    for N in range(7,133,7):
        for offset in (0,3):
            t=D.cut-(N+offset)*DAY
            h=a[(a.start_time>t)&(a.start_time<=t+7*DAY)]
            y=h.groupby('user')[['going','invited']].sum()
            y=y[y.index.isin(u.index[u.joinedAt<=t])].copy()
            if len(y)<50:continue
            y['age']=N
            YT.append(y)
            X.append(features(t,y.index))
    X=pd.concat(X).reset_index(drop=True)
    Y=pd.concat(YT).reset_index(drop=True)
    ids=u.index
    Z=features(D.cut,ids)
    # Scores are produced on the database population first.
    log('matrices',X.shape,Z.shape)
    for target,threshold,tasks_ in [('going',0,[tasks[0],tasks[2]]),('invited',2,[tasks[1]])]:
        y=(Y[target]>threshold).astype(int).values
        weight=np.exp(-Y.age.to_numpy()/60.)
        p=train(X,y,Z,target,weight/weight.mean())
        for task in tasks_:
            idx=ids.get_indexer(D.query(task).user)
            values=np.where(idx>=0,p[idx],.25 if target=='going' else .085)
            if VAL:
                truth=D.labels(task,'val').target
                log(task,'AUC',auc(truth>0,values),'avg',values.mean(),(truth>0).mean())
                if task==tasks[0]:
                    for v in [.4,.45,.5,.55,.6,.65]:log('threshold',v,mae(truth,values>v))
            if task==tasks[0]:values=(values>.525).astype(float)
            D.output(task,values,task==tasks[0])
