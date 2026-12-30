"""Build the training matrix and *database-wide* scoring matrix at one cutoff."""
import time
import numpy as np
import pandas as pd
import polars as pl
from data import DB, load_ads, load_events, daily, ad_features, features, future
from titles import neighbor_features, frequencies
from campaign import campaign
from opportunities import extra_features
from denoise import click_p


def market_forecast(events, end, frame):
    """Approximate overall traffic over the next 4 days from database history.

    Search volume changed substantially even over this short period. Especially
    after May 12, when there are two types of traffic: user-days ending in a
    search with unavailable click flags, and other user-days. Forecast them
    separately if the change is visible. Unlike the y_ columns, this function
    never sees any realized counts after the cutoff.
    """
    day = events['d'].to_numpy()
    vol = np.bincount(day[day >= 0], minlength=end).astype(float)
    adjust = np.ones(len(frame))
    if end <= 17:
        # April 25 was Saturday. Account for the May holiday weekends and
        # some growth in the sampled population in the pre-change period.
        season = np.take([.79,.9,1,1,1,1,.93], np.arange(end+4) % 7)
        for i,k in {6:.8,7:.79,8:.87,9:.96,14:.72,15:.84,16:.97}.items():
            if i<len(season):
                season[i]=k
        prev = vol[:end]/season[:end]
        k = min(6,end)
        typical = np.average(prev[-k:], weights=np.exp(np.arange(k)/3))
        return typical*season[end:].sum()*1.08, adjust

    # Late days: there is roughly one missing-flag search per affected
    # user, after which very little further search history is observed.
    recent = (events.filter(pl.col('d')>=17)
              .with_columns(final_day=pl.col('c').is_null().any().over('d','UserID')))
    stats = (recent.group_by('d').agg(
        users=pl.col('UserID').filter(pl.col('final_day')).n_unique(),
        last=pl.col('final_day').sum(), ordinary=(~pl.col('final_day')).sum())
             .sort('d').to_pandas())
    pool = pl.scan_parquet(DB/'UserInfo.parquet').select(pl.len()).collect().item()
    pool_sizes = pool-stats.users.cumsum()
    per_rem = np.mean(stats.ordinary/pool_sizes)
    remaining = pool_sizes.iloc[-1]
    total=last=0.
    for i in range(end,end+4):
        w=[.82,.94,1.,1.,1.,.99,.93][i%7]
        remaining=max(0.,remaining-stats.users.mean()*w)
        total+=w*(stats['last'].mean()+remaining*per_rem)
        last+=w*stats['last'].mean()

    # Mild category / popularity reweighting for the change in user mix.
    # Estimate shares on the last two observed days, with partial pooling.
    by_ad=recent.group_by('AdID').agg(n=pl.len(),f=pl.col('final_day').sum())
    b=by_ad.to_pandas().set_index('AdID').reindex(frame.AdID,fill_value=0)
    b['cat']=frame.cat.to_numpy()
    b['bucket']=pd.cut(frame.stablen,[0,8,35,110,400,1000,1e7],labels=False).fillna(-1).to_numpy()
    share=b.f.sum()/b.n.sum()
    def smooth(keys,base,weight):
        g=b.groupby(keys)
        return (g.f.transform('sum')+weight*base)/(g.n.transform('sum')+weight)
    s=smooth('cat',share,3000)
    s=.5*s+.5*smooth(['cat','bucket'],s,4000)
    # The recency-weighted history also already contains some of this mix.
    change = last/total - .44*share
    adjust=np.clip(1+.82*change*(s.to_numpy()-share)/(share*(1-share)),.8,1.2)
    adjust/=np.average(adjust,weights=frame.stablen.fillna(0))
    return total,adjust


def add_priors(x, total):
    """Starting guess for the conditional median, corrected by each learner."""
    x=x.copy()
    x['rate']=x.share * total
    # Light heuristic calibration of the native HistCTR field. In particular
    # very small values include a common fallback of .00001.
    p=(x.htrim*.72+.0033*x.zero+.0007-.003*x.hhi)*(.75+.4*x.top)*(.95+.5*x.ac)
    p4=(x.w4_htrim*.72+.0033*x.w4_zero+.0007-.003*x.w4_hhi)*(.75+.4*x.w4_top)*(.95+.5*x.w4_ac)
    p=.4*p+.6*p4.fillna(p)
    x['ctr0']=(p*280+x.click)/(x.obs+280)
    x['pc']=(x.ph.fillna(x.ctr0)*430+x.click)/(x.obs+430)
    # With few trials there is usually one click. The probability of
    # appearing in the positive-click population size-biases the volume;
    # impressions also tend to arrive in groups of up to 3 per user-day.
    # With many trials we approach the shrunk intrinsic CTR instead.
    k=4+8/(x.age+.5)
    def curve(p):
        return 1/(x.rate+k) + p*(.38+.62*x.rate*p/(x.rate*p+3))
    x['p0']=curve(x.ctr0).fillna(.03)
    x['pre']=curve(.85*x.pc+.15*x.ctr0).fillna(.03)
    return x


def build(end,seed):
    tic=time.perf_counter()
    ads=load_ads()
    base=ad_features(ads)
    events=load_events(ads,end)
    days=daily(events)
    # Each history is frozen at its own start. Only attach labels if the
    # whole (start, start+4] window is known by the model-fitting cutoff.
    frames=[]
    for d in range(1,end+1):
        x=features(base,events,days,d)
        if d+4<=end:
            x=x.join(future(events,d))
        frames.append(x)
    df=pd.concat(frames).reset_index()
    print('Histories and labels:',round(time.perf_counter()-tic,1),'s',flush=True)
    # Launch features use each earlier snapshot as well, even when no
    # complete training label is available for that snapshot.
    style=campaign(df,ads)
    use=(df.day<=end-4)|(df.day==end)
    df=df[use].reset_index(drop=True)
    extra=[style[use].reset_index(drop=True),neighbor_features(df,ads),
           frequencies(ads,end),extra_features(ads,events,end)]
    for a in extra:
        assert np.array_equal(a.AdID,df.AdID) and np.array_equal(a.day,df.day)
    df=pd.concat([df]+[a.drop(columns=['AdID','day']) for a in extra],axis=1)
    del extra,frames,style
    print('All features:',df.shape,round(time.perf_counter()-tic,1),'s',flush=True)
    # Market shares are against the entire inventory, not the queried ads.
    df['share']=df.stablen/df.groupby('day').stablen.transform('sum')
    train=df[(df.day<=end-4)&(df.y_n>0)].copy()
    score=df[df.day==end].drop(columns=[c for c in df if c.startswith('y_')]).copy()
    del df
    forecast,mix=market_forecast(events,end,score)
    print('Expected overall impressions:',round(forecast),flush=True)
    train,score=click_p(train,score,seed=seed)
    # For completed training windows the overall count is known and used
    # to normalize the training target. Substitute our forecast at scoring.
    train=train[train.day>=2].copy()
    train=add_priors(train,train.groupby('day').y_n.transform('sum'))
    score=add_priors(score,forecast*mix)
    assert (train.day+4<=end).all()
    return train,score
