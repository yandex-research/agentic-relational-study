"""Study trajectories. Match against the much larger registry of trials
(not just trials with significance tests). Similarity entirely unsupervised.
This includes studies with a later start but still within the DB snapshot at
which the prediction is being made.
"""
import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
from history import incidence


def tokens(s):
    s=s.lower()
    return re.findall(r'(?<!\w)[a-z]{2,6}[- ]?\d{2,8}[a-z]?(?!\w)|[a-z]{3,}',s)


def make_features(db,d,block=128):
    a=db.st
    ids=a.index
    j=ids.get_indexer(d.index)
    t0=(a.start_date.values.astype('datetime64[D]')-np.datetime64('2000-01-01')).astype(np.int32)
    origin=(d.timestamp.values.astype('datetime64[D]')-np.datetime64('2000-01-01')).astype(np.int32)
    def tf(field,cut):
        x=HashingVectorizer(n_features=2**21,analyzer=tokens,alternate_sign=False,lowercase=False,norm=None,dtype='float32',binary=True).transform(field)
        ref=t0<12*365
        df=x[ref].getnnz(axis=0).astype(np.float32)
        idf=np.minimum(np.log((ref.sum()+5)/(df+5)),7.8)
        idf[df>cut*ref.sum()]=0
        x.data*=idf[x.indices]
        x.eliminate_zeros()
        return normalize(x)
    title=tf(a.brief_title.fillna('')+' '+a.official_title.fillna(''),.02)
    summ=tf(a.brief_summaries.fillna(''),.018)
    co=normalize(incidence(db.condition,ids,'condition'))
    inter=normalize(incidence(db.intervention,ids,'intervention'))
    def combine(mats,wts):
        return hstack([m*np.float32(w**.5) for m,w in zip(mats,wts)],format='csr')
    x=combine([title,summ,co,inter],[.53,.29,.11,.07])
    xt=x.T.tocsr()
    # clinical design, size and site info for registries
    ph=a.phase.map({'Early Phase 1':1,'Phase 1':1,'Phase 1/Phase 2':1.5,'Phase 2':2,'Phase 2/Phase 3':2.5,'Phase 3':3,'Phase 4':4,'Not Applicable':0}).fillna(-1).values
    source=pd.factorize(a.source)[0]
    ind=a.source_class.eq('INDUSTRY').values
    en=a.enrollment.fillna(0).values
    sites=db.facility.groupby('nct_id').size().reindex(ids,fill_value=0).values
    rnd=db.de.reindex(ids).allocation.eq('Randomized').to_numpy()
    results=[]
    # Top and weighted summaries for nearby topics, especially those with
    # the same lead organization. No registration from beyond origin used.
    for i in range(0,len(d),block):
        jj=j[i:i+block]
        sim=(x[jj]@xt).tocsr()
        for k,r in enumerate(jj):
            sl=slice(sim.indptr[k],sim.indptr[k+1]);v=sim.indices[sl];sc=sim.data[sl]
            today=origin[i+k]
            valid=(t0[v]<=today)&(v!=r)&(sc>.035)
            v=v[valid];sc=sc[valid]
            dat={};results.append(dat)
            if not len(v): continue
            own=source[v]==source[r]
            since=t0[v]-t0[r]
            after=since>0
            sameph=ph[v]==ph[r];sameind=ind[v]==ind[r]
            reg=(ph[v]>=3);near=(np.abs(since)<=270)
            e=en[v];ns=sites[v]; N=en[r]
            eff=(e+1)/(ns+1)
            sc=sc.astype('float64')
            masks = dict(all=sc>0, own=own, postown=own&after,
                         post3=after&reg, close=near&own,
                         sibling=near&own&sameph, muchbigger=own&(e>N*2))
            for k1, m in masks.items():
                sv = sc[m]
                dat['kmax_'+k1] = sv.max(initial=0.)
                dat['kmass_'+k1] = np.sum(sv**3)
            for k1,m in dict(own=own,all=sc>0,postown=own&after,phase=sameph&sameind).items():
                w=sc[m]**4
                w=w/(w.sum()+.001)
                dat['k_enrel_'+k1]=w@np.log((N+5)/(e[m]+5))
                dat['k_effrel_'+k1]=w@np.log(((N+1)/(sites[r]+1))/eff[m])
                dat['k_small_'+k1]=w@(e[m]<25)
                dat['k_rnd_'+k1]=w@rnd[v[m]]
                dat['k_reg_'+k1]=w@reg[m]
                dat['k_age_'+k1]=w@since[m]
            dat['km_fracown']=dat['kmass_own']/(dat['kmass_all']+.01)
    return pd.DataFrame(results,index=d.index).fillna(0).astype('float32')
