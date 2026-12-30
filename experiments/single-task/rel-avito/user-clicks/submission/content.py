"""Listing title and interest features."""
import numpy as np
import polars as pl
from polars import col as C
import scipy.sparse as sp
import duckdb
from events import DATA
from features import agg, mean
import pandas as pd
from sklearn.preprocessing import normalize
import time

def text_matrix():
    start=time.time();db=duckdb.connect();db.execute('set threads=10')
    ad=db.sql(f"""select AdID::int ad, Title as title,CategoryID::integer cat,IsContext ctx from '{DATA}/db/AdsInfo.parquet' order by 1""").pl()
    db.close()
    # Tokenize into prefixes, retaining exact identifiers for short numbers
    words=ad.select('ad',C('title').str.to_lowercase().str.extract_all('[a-zа-яё0-9]{2,}').alias('word')).explode('word').drop_nulls().with_columns(C('word').str.slice(0,6))
    terms=words.group_by('word').len().filter(C('len')>=50).sort('word').with_row_index('wid')
    a=words.join(terms,on='word',how='inner');print('words',a.shape,terms.shape,round(time.time()-start,1),flush=True)
    ind=a['ad'].to_numpy();tok=a['wid'].to_numpy(); n=len(ad)
    X=sp.coo_matrix((np.ones(len(ind),dtype='float32'),(ind,tok)),shape=(n,len(terms))).tocsr();X.data[:]=1.
    del a,words
    df=np.asarray(X.sum(0)).ravel()
    idf=np.log(n/(df+1.)).astype('float32');norm=normalize(X.multiply(idf).tocsr());
    prop=ad.select('ad',C('title').str.len_chars().alias('chars'),C('title').str.count_matches('[0-9]').alias('num'),C('title').str.count_matches('[a-zA-Z]').alias('latin'),C('title').str.count_matches('[A-ZА-ЯЁ]').alias('cap'),C('title').str.count_matches(' ').alias('space')).to_pandas().set_index('ad')
    prop['rare']=(X@idf)/np.maximum(1,X.getnnz(1)); prop['known']=X.getnnz(1)
    ctx=ad['ctx'].to_numpy()==1
    rates=np.log1p(1e3*np.asarray(X[ctx].sum(0)).ravel()/(df+250))
    prop['adv']=(X@rates)/np.maximum(1,X.getnnz(1))
    prop['sumadv']=X@rates
    cat=ad['cat'].to_numpy()
    c_max,c_mu,c_n=np.zeros((3,n),dtype='float32')
    for key in np.unique(cat[ctx]):
        ids=np.where((cat==key)&~ctx)[0];other=norm[(cat==key)&ctx]
        if len(ids)==0: continue
        for i in range(0,len(ids),30000):
            lt=ids[i:i+30000];sim=norm[lt]@other.T
            c_max[lt]=np.asarray(sim.max(axis=1).toarray()).ravel()
            c_mu[lt]=np.asarray(sim.mean(axis=1)).ravel()
            c_n[lt]=np.asarray((sim>.15).sum(axis=1)).ravel()
    prop['ctxsim']=c_max;prop['ctxavg']=c_mu;prop['ctxbin']=c_n
    print('text',norm.shape,round(time.time()-start,1),flush=True)
    return norm,pl.from_pandas(prop.astype('float32').reset_index())

def summarized(v,s,meta,t):
    b=v.filter(C('d')<t).select('u','ad','d','cat','price').join(meta,on='ad',how='left')
    q={}
    for k in ['rare','adv','sumadv','ctxsim','ctxavg','ctxbin','known','space','chars','cap','num','latin']:
        q[k]=mean(k);q[k+'max']=C(k).max();q[k+'sd']=C(k).std()
    q['has']=(C('ctxsim')>.18).mean();q['ntop']=(C('ctxsim')>.18).sum()
    q['high']=(C('ctxsim')>.45).mean();q['nhigh']=(C('ctxsim')>.45).sum()
    q['adselig']=C('ctxsim').filter(C('ctxsim')>0).mean();q['neng']=(C('latin')>0).mean()
    q['nnum']=(C('num')>0).mean();q['ncap']=(C('cap')>=3).mean();q['cday']=C('d').filter(C('ctxsim')>.18).n_unique()
    return agg(b,q,'tex_').to_pandas().set_index('u')


def by_user(x,v,t,n_users):
    g=v.filter((C('d')<t)&C('ad').is_not_null()).select('u','ad')
    mat=sp.coo_matrix((np.ones(len(g),dtype=np.float32),(g['u'].to_numpy(),g['ad'].to_numpy())),shape=(n_users,x.shape[0])).tocsr()
    mat.data[:]=1.
    return mat@x


def text_other(X,s,t,z):
    # User's interest profile vs the titles of users engaging with sponsored ads
    a=np.asarray(X.sum(1)).ravel();X=normalize(X)
    deg=np.diff(X.indptr)
    f=pd.DataFrame({'tex_degree':deg,'tex_sum':a,'tex_person':np.asarray(X.sum(1)).ravel()},index=z.index)
    f['tex_ratio']=deg/(z.vads+1)
    f['tex_share']=f['tex_person']/(np.sqrt(deg+1))
    f['tex_mass']=a/(z.vads+1)
    f['tex_max']=np.asarray(X.max(axis=1).toarray()).ravel()
    a=(z.s>0).values.astype('float32')
    one=(z.v>0).values.astype('float32')
    def peers(w):return X@(X.T@w)-w*(deg>0)
    wu=peers(one).clip(min=0);su=peers(a).clip(min=0)
    f['tex_wu']=wu;f['tex_su']=su;f['tex_seen']=(su+10)/(wu+10)
    for k in ['sy','s','se','v','s_pd','vorganic2']:
        w=z[k].values
        f['tex_'+k]=(peers(w).clip(min=0)+25*w[one>0].mean())/(wu+25)
        f['tex_'+k+'_user']=(peers(np.log1p(w)).clip(min=0)+25*np.log1p(w[one>0]).mean())/(su+25)
    return f
