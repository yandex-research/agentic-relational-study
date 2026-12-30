"""Title neighbours, audience/advertiser priors and word popularity features."""
import re
from collections import Counter
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from data import DB, START, load_ads


def clean(title):
    return re.sub(r'[^а-яa-z0-9]+',' ',title.lower().replace('ё','е')).strip()


def words(text):
    return [s[:5] for s in clean(text).split() if len(s)>=3 and not s.isdigit()]


def neigh_graph(ads,k=70):
    """KNN within category by lexical and price similarity."""
    title=ads.Title.fillna('')
    t=title.map(clean)
    term=TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,
                         sublinear_tf=True,dtype=np.float32).fit_transform(t)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,
                         sublinear_tf=True,dtype=np.float32).fit_transform(t)
    # prefix carries more product type info than the end of the descriptor
    pref=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=2,
                          dtype=np.float32).fit_transform(t.str.slice(0,14))
    mat=normalize(hstack([term*.65,char,pref*.48],format='csr'))
    price=ads.Price.fillna(0).to_numpy()
    logp=np.log(price+10)
    idx=np.zeros((len(ads),k),dtype='int32'); w=np.zeros((len(ads),k),'float32')
    sim=np.zeros_like(w)
    for inds in ads.groupby(ads.CategoryID.fillna(-1)).indices.values():
        x=mat[inds]
        for i in range(0,len(inds),512):
            ii=inds[i:i+512]
            base=(mat[ii]@x.T).toarray()
            dist=np.abs(logp[ii,None]-logp[None,inds])
            # slight preference for similar prices/campaigns
            g=base*(.74+.26*np.exp(-dist))+.09*np.exp(-dist)+.05*(price[ii,None]==price[None,inds])
            g[np.arange(len(ii)),np.arange(i,i+len(ii))]=-1
            n=min(k,len(inds)-1)
            ids=np.argsort(-g,axis=1)[:,:n]
            idx[ii,:n]=inds[ids]
            w[ii,:n]=np.take_along_axis(g,ids,axis=1)
            sim[ii,:n]=np.take_along_axis(base,ids,axis=1)
    weights=(w+0.03)**2.4*(w>0)
    weights/=weights.sum(1,keepdims=True)
    features=pd.DataFrame(dict(sim1=sim[:,0],sim5=sim[:,:5].mean(1),sim50=sim[:,:50].mean(1),
              n_close=(sim>.4).sum(1), kn_dprice=(weights*(logp[:,None]-logp[idx])).sum(1),
              kn_aprice=(weights*np.abs(logp[:,None]-logp[idx])).sum(1),
              kn_same_price=(weights*(price[:,None]==price[idx])).sum(1),
              kn_eff=1/(weights**2).sum(1)),index=ads.index)
    graph=csr_matrix((weights.ravel(),idx.ravel(),np.arange(0,idx.size+1,k)),shape=(len(ads),len(ads)))
    return features,graph


def neighbor_features(df,ads=None):
    if ads is None: ads=load_ads()
    sim,graph=neigh_graph(ads)
    cat=ads.CategoryID.fillna(-1)
    out=[]
    for day,frame in df.groupby('day',sort=True):
        x=frame.set_index('AdID').reindex(ads.index)
        seen=(x.n>0)
        active=(x.n4>0)
        new=(active & (x.age<4))
        r=x.rateblend.fillna(0)
        # conditional log CTR proxy from recent impression counts of similar ads
        n=x.n4
        wt=1.0-np.exp(-n/100)
        logy=np.log(1/(n.clip(1))+.0045)
        a=pd.DataFrame(dict(seen=seen,active=active,new=new,hot=(r>50),rare=(r<6)&seen,
                             rlog=np.log1p(r),nlog=np.log1p(n),n=n,c=x.w4_click,
                             weight=wt,wy=wt*logy,wsmall=wt*(n<=10),
                             expn=np.minimum(n,300),newn=n*new, newlog=np.log1p(n)*new,
                             ctr=x.htrim,top=x.top,kw=x.kw,ac=x.ac,hz=x.zero,
                             multi=x.multi.clip(1,8), disp=x.floc,
                             uq=x.uq/(x.u+.1), geo=x.geo1+x.geo2, trend=x.etu3.clip(0,4)),index=ads.index).fillna(0).astype('float32')
        cc=a.groupby(cat).transform('mean')
        catctr=a.c.groupby(cat).transform('sum')
        catn=a.n.groupby(cat).transform('sum')
        cc['cr']=(catctr+5)/(catn+850)
        cc['logy']=cc.wy/cc.weight.clip(.0001)
        cc['small']=cc.wsmall/cc.weight.clip(.0001)
        cc['logr']=cc.rlog/cc.seen.clip(.001)
        cc['lognew']=cc.newlog/cc.new.clip(.001)
        for col in ['kw','top','multi','ac','hz']:
            cc[col]=cc[col]/cc.seen.clip(.001)
        nb=pd.DataFrame(graph @ a.to_numpy(),index=ads.index,columns=a.columns)
        nb['cr']=(nb.c+cc.cr*16)/(nb.n+16)
        nb['logy']=(nb.wy+.02*cc.logy)/(nb.weight+.02)
        nb['small']=(nb.wsmall+.02*cc.small)/(nb.weight+.02)
        nb['logr']=nb.rlog/nb.seen.clip(.001)
        nb['lognew']=nb.newlog/nb.new.clip(.001)
        nb['neww']=nb.newn/(1+nb.n)
        for col in ['ctr','kw','top','ac','hz','multi','disp','uq','geo','trend']:
            nb[col]=nb[col]/nb.seen.clip(.001)
        nb['relrate']=r/(np.exp(nb.logr)+1)
        use_cc='seen active new hot rare n cr logy small logr lognew kw top multi ac hz'.split()
        full=pd.concat([sim,cc[use_cc].add_prefix('cat_'), nb.drop(columns=['wy','wsmall','rlog','newlog']).add_prefix('kn_')],axis=1)
        full['day']=day
        out.append(full)
    return pd.concat(out).reset_index()


def frequencies(ads,end):
    """Estimate product popularity on Avito from regular listings and keyword traffic."""
    import datetime
    cutoff=START+datetime.timedelta(days=int(end))
    terms=[words(t) for t in ads.Title.fillna('')]
    ctx=Counter(w for t in terms for w in set(t))
    # use a common 5-letter prefix to pool some of the inflected forms
    org=(pl.scan_parquet(DB/'AdsInfo.parquet')
        .filter(pl.col('IsContext')==0).select('Title')
        .with_columns(token=pl.col('Title').str.to_lowercase().str.replace_all('ё','е')
            .str.extract_all('[а-яa-z0-9]{3,}')).select('token').explode('token')
        .select(pl.col('token').str.slice(0,5)).filter(pl.col('token').is_in(list(ctx)))
        .group_by('token').len().collect())
    org=dict(org.iter_rows())
    qs=(pl.scan_parquet(DB/'SearchInfo.parquet')
         .filter((pl.col('SearchDate')<=cutoff)&pl.col('SearchQuery').is_not_null())
         .select(d=(pl.col('SearchDate')-START).dt.total_seconds().sub(1).floordiv(86400), q='SearchQuery')
         .group_by('d','q').len().collect())
    counts=[Counter() for _ in range(end)]
    for d,q,n in qs.iter_rows():
        if d<0: continue
        for w in set(words(q)):
            counts[d][w]+=n
    lens=np.array([max(1,len(x)) for x in terms])
    vocab=pd.Index(list(ctx))

    col=vocab.get_indexer([w for t in terms for w in (t or [''])])
    starts=np.cumsum(lens)-lens
    def arr(c):return np.array([c.get(w,0) for w in vocab]+[0],float)[col]
    def feat(vals,pre):
        return {pre+'_1':vals[starts],pre+'_max':np.maximum.reduceat(vals,starts),
                pre+'_sum':np.add.reduceat(vals,starts),
                pre+'_lg':np.add.reduceat(np.log1p(vals),starts)/lens,
                pre+'_count':np.add.reduceat((vals>0).astype(int),starts)}
    c=arr(ctx); m=arr(org)
    base={**feat(c,'ctx'),**feat(m,'org'),**feat(m/(1+c),'den')}
    qcnt=Counter()
    out=[]
    for d in range(1,end+1):
        qcnt.update(counts[d-1]); q=arr(qcnt)/d
        if d>end-4 and d!=end:continue
        f=pd.DataFrame({**base,**feat(q,'query'),**feat(q/(1+c),'demand'),**feat(q/(100+m),'ratio')},index=ads.index)
        f['day']=d
        out.append(f)
    return pd.concat(out).reset_index()

