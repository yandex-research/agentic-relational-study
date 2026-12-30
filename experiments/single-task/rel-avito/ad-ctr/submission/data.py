"""Frozen ad histories and rolling four-day labels for rel-avito."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

DB = Path('/input/relbench/rel-avito/db/')
START = datetime.datetime(2015, 4, 25)
TEST_DAY = 19


def load_ads():
    # Only contextual ads get click labels. They appear in SearchStream as type 3.
    return (pl.scan_parquet(DB/'AdsInfo.parquet')
              .filter(pl.col('IsContext') == 1)
              .select('AdID', 'Title', 'Price', 'CategoryID')
              .sort('AdID').collect().to_pandas().set_index('AdID'))


def load_events(ads, end=TEST_DAY):
    # Relative times in days; a row at midnight belongs to the window ending then.
    cutoff = START + datetime.timedelta(days=int(end))
    s = (pl.scan_parquet(DB/'SearchStream.parquet')
         .filter((pl.col('SearchDate') <= cutoff) & (pl.col('ObjectType') == 3)
                 & pl.col('SearchID').is_not_null())
         .select('AdID','SearchID', t=(pl.col('SearchDate')-START).dt.total_seconds()/86400.,
                 top=(pl.col('Position') == 1), h=pl.col('HistCTR'),
                 c=pl.col('IsClick').cast(pl.Int32)).collect())
    i = (pl.scan_parquet(DB/'SearchInfo.parquet').filter(pl.col('SearchDate') <= cutoff)
         .select('SearchID','UserID',q=pl.col('SearchQuery'),
                 lid=pl.col('LocationID'), cid=pl.col('CategoryID'), login=pl.col('IsUserLoggedOn')).collect())
    cat = pl.DataFrame({'AdID':ads.index.to_numpy(), 'acat':ads.CategoryID.fillna(-1).to_numpy(np.int64)})
    s = (s.join(i,on='SearchID',how='left').join(cat,on='AdID',how='left')
         .with_columns(d=pl.col('t').ceil().cast(pl.Int32)-1, kw=pl.col('q').is_not_null(),
                       same=pl.col('cid') == pl.col('acat'), zero=pl.col('h') <= 0.0000101,
                       allcat=pl.col('cid') == 0)
         .sort('AdID','t','SearchID'))
    return s


def ad_features(ads):
    title = ads.Title.fillna('')
    cat = ads.CategoryID.fillna(-1)
    t = title.str.lower().str.replace('ё','е').str.replace('[^a-zа-я0-9]+',' ',regex=True).str.strip()
    first = t.str.split().str[0].fillna('')
    first2 = t.str.split().str[:2].str.join(' ')
    price = ads.Price.fillna(-1)
    return pd.DataFrame(dict(
        cat=cat, price=price, pr_rank=price.groupby(cat).rank(pct=True),
        n_cat=cat.map(cat.value_counts()), n_price=price.map(price.value_counts()),
        end0=price%10, end00=price%100, n_title=t.map(t.value_counts()),
        n_first=first.map(first.value_counts()), n_first2=first2.map(first2.value_counts()),
        l_title=title.str.len(), nw_title=t.str.count(' ')+1,
        digits=title.str.count('[0-9]'), latin=title.str.count('[A-Za-z]'),
        special=title.str.count(r'[^\w\s]'),upper=title.str.count('[A-ZА-Я]'),
        cyr=title.str.count('[а-яА-Я]'),
    ), index=ads.index)


def stats(sub, prefix='', level=1):
    """Exposure, audience, serving mechanism and click statistics of a time slice."""
    c = pl.col
    h = c('h')
    agg = dict(n=pl.len(),u=c('UserID').n_unique(),click=c('c').sum(),
               h=h.mean(), top=c('top').mean(), kw=c('kw').mean(),
               zero=c('zero').mean(), ac=c('allcat').mean(), loc=c('lid').n_unique())
    if level>=1:
        agg.update(days=c('d').n_unique(),first=c('t').min(),last=c('t').max(),tavg=c('t').mean(),
                   obs=c('c').count(),ctr=c('c').mean(),
                   hm=h.median(), hsd=h.std(), hl=h.last(), hmax=h.max(),
                   uniqh=h.n_unique(), login=c('login').mean(), same=c('same').mean(),
                   n_top=c('top').sum(), n_q=c('kw').sum(),n_ac=c('allcat').sum(),
                   n_nonq=(~c('kw')).sum(), n_low=(~c('top')).sum(),
                   uq=c('q').drop_nulls().n_unique(), uc=c('cid').n_unique(),
                   n_zt=(c('zero') & c('top')).sum(),
                   n_hq=(c('kw') & c('top')).sum(), n_nz=(~c('zero')).sum(),
                   geo1=(c('lid')==497).mean(),geo2=(c('lid')==334).mean(),
                   htrim=h.clip(0.0005,0.025).mean(), hlog=h.log().mean(),
                   hgood=((h > 0.002) & (h <= 0.025)).mean(),
                   hhi=(h>0.025).mean(), hlow=(h<0.002).mean(),
                   htop=h.filter(c('top')).mean(), hq=h.filter(c('kw')).mean(),
                   hnq=h.filter(~c('kw')).mean())
    if level>=2:
        agg.update(hmin=h.min(),h25=h.quantile(.25),h75=h.quantile(.75),
                   hfirst=h.first(),tsd=c('t').std(),
                   gap=c('t').diff().max(),uw=(c('t').diff()>0.02).sum(),
                   uh=c('t').mul(24).floor().n_unique(),
                   uh0=c('UserID').filter(c('zero')).n_unique(),
                   uq0=c('UserID').filter(~c('kw')).n_unique(),
                   u_kw=c('UserID').filter(c('kw')).n_unique(),
                   utop=c('UserID').filter(c('top')).n_unique(),
                   ulast=c('UserID').filter(~c('top')).n_unique(),
                   u_ac=c('UserID').filter(c('allcat')).n_unique(),
                   q_len=c('q').str.len_chars().mean(),
                   qtop=c('top').filter(c('kw')).mean(),
                   top_hz=c('zero').filter(c('top')).mean(),
                   kw_hz=c('zero').filter(c('kw')).mean(),
                   nonq_hz=c('zero').filter(~c('kw')).mean(),
                   hlowpos=h.filter(~c('top')).mean(),
                   c_kw=c('c').filter(c('kw')).sum(), c_top=c('c').filter(c('top')).sum(),
                   hlast3=h.tail(3).mean(), toplast=c('top').tail(5).mean(),
                   kwlast=c('kw').tail(5).mean(),
                   nzlast=c('zero').tail(5).mean())
    res = sub.group_by('AdID').agg(**agg).to_pandas().set_index('AdID')
    n = res['n'].astype(float)
    res['multi']=n/res.u
    res['floc']=res['loc']/res.u
    if level>=1:
        res['fh']=res.uniqh/res.u
        res['nperday']=n/res.days
        res['c_smooth']=(res.click+1)/(res.obs+150)
        res['mixctr']=(res.click+res.htrim*150)/(res.obs+150)
    return res.add_prefix(prefix)


def daily(events):
    s=events.group_by('d','AdID').agg(n=pl.len(),u=pl.col('UserID').n_unique())
    return s.to_pandas()


def series_features(h, dailies, d):
    """Aggregate daily histories. Rates in units of impressions or users per 4 days."""
    df = dailies[(dailies.d<d)&(dailies.d>=0)]
    mat = df.pivot(index='AdID', columns='d').reindex(h.index).fillna(0)
    n = mat['n'].values.astype(float)
    u = mat['u'].values.astype(float)
    shift = d-np.arange(d)-.5
    age = d-h['first'].values
    span = h['last'].values-h['first'].values
    rec = d-h['last'].values
    nn,uu=h['n'].values,h['u'].values
    r = dict(age=age, rec=rec, normrec=rec/(age+.01),
             life=span, ratioactive=h.days/(age+1), avg_rec=d-h.tavg,
             trend=(d-h.tavg)/(age+0.01),firstday=d-age,
             urate4=4*uu/d,nrate4=4*nn/d,
             raten=4*nn/(age+.6), rateu=4*uu/(age+.6),
             raten2=4*nn/(span+.8), rateu2=4*uu/(span+.8),
             rate_na=4*nn/(age+np.minimum(d-age,age/(uu+1))+.1),
             lateness=rec*uu/(age+.25),
             umax=u.max(1), nmax=n.max(1), maxfrac=u.max(1)/uu,
             days2=(u>=2).sum(1), days3=(u>=3).sum(1),
             userdays=u.sum(1),dup_ud=u.sum(1)/uu,
             ndiff=((u>0)&(np.roll(u,1,1)>0)).sum(1),
             neff=nn**2/(n**2).sum(1),ueff=u.sum(1)**2/(u**2).sum(1),
             varratio=n.var(1)/n.mean(1))
    for k in (1,2,3,4,6,8):
        t=min(k,d)
        r[f'n{k}']=n[:,-t:].sum(1)
        r[f'u{k}']=u[:,-t:].sum(1)
        r[f'nu{k}']=r[f'n{k}']/(r[f'u{k}']+.1)
        r[f'tn{k}']=r[f'n{k}']*d/(t*nn)
        r[f'n{k}rate']=r[f'n{k}']*4/t
        if k in (4,8):
            r[f'da{k}']=(u[:,-t:]>0).sum(1)
            r[f'u{k}rate']=r[f'u{k}']*4/t
            r[f'n{k}max']=n[:,-t:].max(1)
            r[f'u{k}max']=u[:,-t:].max(1)
    # Exponential filters; also correct the denominator for the active age
    # of an ad, with a partial-day offset for uncertainty in its actual launch.
    for k in (1,3,6):
        w=np.exp(-shift/k)
        for name,x in [('n',n),('u',u)]:
            weighted=x@w
            r[f'ew{name}{k}']=4*weighted / w.sum()
            r[f'ead{name}{k}']=4*weighted / (k*(1-np.exp(-np.minimum(d,age+.6)/k)))
            r[f'et{name}{k}']=d*weighted / (x.sum(1)*w.sum())
    r['ru4']=4*r['u4']/np.minimum(d,np.minimum(4,age+.6))
    r['rn4']=4*r['n4']/np.minimum(d,np.minimum(4,age+.6))
    r['rn8']=4*r['n8']/np.minimum(d,np.minimum(8,age+.6))
    r['rateblend']=.5*r['eadn3']+.3*r['eadn6']+.2*r['raten']
    r['urateblend']=.5*r['eadu3']+.3*r['eadu6']+.2*r['rateu']
    r['stablen']=.6*r['rateblend']+1.1*r['urateblend']
    r['rough_y']=1/(r['stablen']+8)+.68*h['mixctr']
    return pd.DataFrame(r,index=h.index)


def features(adf,events,dailies,d):
    sub = events.filter(pl.col('t') <= d)
    h=stats(sub,level=2)
    sr=series_features(h,dailies,d)
    frames=[adf,h,sr]
    for k in (1,4):
        q = stats(sub.filter(pl.col('t')>d-k), f'w{k}_',int(k==4))
        if k==4:
            q['w4_speed']=q.w4_n/(d-q.w4_first+.4)
        frames.append(q)
    x=pd.concat(frames,axis=1).reindex(adf.index)
    for c in ('n','u','days','click','n4','u4','w4_n','w4_u','w1_n','w1_u'):
        x[c]=x[c].fillna(0)
    x['day']=d
    return x.astype('float32')


def future(events,d):
    """Only for training labels/scoring. All these column names begin with y_."""
    sub = events.filter((pl.col('t') > d)&(pl.col('t') <= d+4))
    y = stats(sub, 'y_', level=1)
    y['y_ctr'] = y['y_click']/y['y_n']
    y.drop(columns=['y_first','y_last','y_tavg'],inplace=True)
    return y.astype('float32')


