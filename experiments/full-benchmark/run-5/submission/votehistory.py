"""Forecast votes on previously active questions from the attention to their threads."""
from common import *
P='PostId'; G='ParentId'; C=pl.col

def history(D):
    p=D.scan('posts','CreationDate').select(C('Id').alias(P),G,(C('PostTypeId')==1).alias('ask'))
    v=D.scan('votes','CreationDate').filter(C('VoteTypeId')==2).select(P,((D.cut-C('CreationDate')).dt.total_seconds()/86400).cast(pl.Float32).alias('t'))
    v=v.join(p,on=P).filter(C('ask')|C(G).is_not_null()).with_columns(pl.coalesce(G,P).alias('thread'))
    return v.group_by('thread','t').agg(C('ask').sum().cast(pl.Float32).alias('q'),pl.len().cast(pl.Float32).alias('v')).sort('thread','t').collect().rename({'thread':P})

def extra(v,n):
    w=v.filter(C('t')>=n).with_columns((C('t')-n).alias('t'))
    t=C('t')
    feats=[]
    for tag in ['q','v']:
        k=C(tag)
        feats.extend([k.max().alias(tag+'daymax'),k.filter(t<365).max().alias(tag+'dayyear'),k.filter(t<=30).max().alias(tag+'lastmonth')])
        for p in [45,120,250,450,700,1100]:
            wt=(-t/p).exp()
            feats.extend([((k*wt).sum()*91/p).alias(tag+'wt'+str(p)),((k.pow(.6)*wt).sum()*91/p).alias(tag+'adj'+str(p))])
        for p in [91,182,365,730,1460]:
            m=t<p
            feats.extend([k.filter(m).sum().alias(tag+'this'+str(p)),k.filter((t>=p)&(t<2*p)).sum().alias(tag+'prev'+str(p)),(k.filter(m)>0).sum().alias(tag+'d'+str(p)),
                          k.filter(m).pow(.5).sum().alias(tag+'sqrt'+str(p))])
        for j in range(10):
            feats.append(k.filter(t.is_between(j*91,j*91+90)).sum().alias(tag+'quarter'+str(j)))
        feats.extend([(t.filter(k>0).min()).alias(tag+'ago'),k.filter(t<7).sum().alias(tag+'week'),k.filter(t<=1).sum().alias(tag+'now'),
                  ((t.filter(k>0)//30).n_unique()).alias(tag+'mths'), ((t.filter(k>0)//91).n_unique()).alias(tag+'seasons')])
    d=w.group_by(P).agg(feats)
    derived=[]
    for k in ['this91','this182','this365','this730','this1460','wt45','wt120','wt250','wt450','wt700','adj250','adj450','d365']:
        derived.append(((C('q'+k)+.35)/(C('v'+k)+1)).alias('ratio_'+k))
    for tag in ['q','v']:
        for p in [91,182,365,730]:
            derived.extend([((C(tag+'this'+str(p))+.38)/(C(tag+'prev'+str(p))+1)).alias(tag+'trend'+str(p)),(C(tag+'d'+str(p))/(C(tag+'this'+str(p))+1)).alias(tag+'days'+str(p))])
    d=d.with_columns(derived)
    return d

def panel(v,path,n):
    x=pl.read_parquet(path/f'post_{n}.parquet').join(pl.read_parquet(path/f'posex_{n}.parquet'),on=P,how='left',maintain_order='left')
    sel=(C('tot365')>=3)|(C('vn365')>=1)|(C('age')<=12)
    x=x.filter(sel).join(extra(v,n),on=P,how='left',maintain_order='left')
    x=x.with_columns((C('qadj250')*C('age').clip(1,570).pow(-.6)*44).alias('norm_q'),(C('vwt450')*C('ratio_this365')).alias('smoothed'),
                (C('vwt450')*C('ratio_this1460')).alias('historical'))
    return x.cast({k:pl.Float32 for k in x.columns if k!=P})

def load(D,path,steps):
    v=history(D)
    z=panel(v,path,0)
    sets=[panel(v,path,n) for n in steps if n]
    x=pl.concat(sets)
    y=x['yv'].to_numpy()
    log('training active questions',x.shape,z.shape)
    return x.select(z.columns).drop(P),y,z.drop(P),z[P].to_numpy()


def predict(x,y,z,ev):
    from scipy.stats import poisson
    from tfm import filter_features,kumo
    # Questions with negligible recent activity have a zero median; fit
    # the distribution for the more active questions and newly made posts.
    m=lgb(x,y,z,True,n_estimators=225,num_leaves=28,min_child_samples=220,
          learning_rate=.058,objective='poisson',show=True)
    ev(np.round(m*.8),'poisson')
    ps=[]
    for k in range(1,6):
        ps.append(xgb(x,y>=k,z,num_round=270 if k==1 else 150,max_depth=5,
                      min_child_weight=60,eta=.073,show=k==1))
    # Model the log residual relative to a question's own prior upvotes
    # and its share of upvotes on the thread. Give high-volume examples
    # extra representation in the training context.
    def baseline(df):
        return (.46*df['qwt450']+.32*df['qwt250']+.22*df['historical']).fill_null(0).to_numpy()
    b=baseline(x);bz=baseline(z)
    prob=((b+.08)**.65).astype('float64')
    ix=np.random.default_rng(SEED+11).choice(len(x),38000,replace=False,p=prob/prob.sum())
    tr=x[ix].to_pandas()
    cols=filter_features(tr,np.log(y[ix]+.5),100,True)
    residual=kumo(tr[cols],np.log((y[ix]+.68)/(b[ix]+.68)),z.select(list(cols)),reg=True,n=4)
    center=(np.exp(residual.clip(-6,6))*(bz+.68)-.68).clip(0)
    ev(np.round(center),'kumo')
    # Convert the smooth estimate into votes for each of the five
    # integer thresholds and combine with two other tail estimates.
    t=np.arange(5)[:,None]
    smooth=expit(3.2*(center[None,:]-.5-t)/np.sqrt(t+1))
    dist=.32*np.array(ps)+.32*poisson.sf(t,.94*m)+.36*smooth
    pred=(dist>.5).sum(0)
    return np.where(pred<5,pred,np.maximum(5,np.round(.5*(m-.4)+.5*center)))
