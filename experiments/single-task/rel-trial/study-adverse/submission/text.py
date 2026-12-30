"""Sparse trial representations, supervised text scores and related-study features."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
import torch

from sparse_ops import CSR


def vectorize(x, n):
    """x has the training rows first, then the rows to transform. Train-only vocab/IDF."""
    def tf(col, **kw):
        c=col.fillna('')
        t=TfidfVectorizer(dtype=np.float32, **kw)
        tr=t.fit_transform(c.iloc[:n]); va=t.transform(c.iloc[n:])
        r=sp.vstack([tr,va],format='csr'); r.sort_indices()
        return r
    def bag(col, min_df=4, max_features=60000, ngram=2):
        return tf(col, sublinear_tf=True, ngram_range=(1,ngram), min_df=min_df,
                  max_features=max_features, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9]+\b')
    def category(col, split='|'):
        return tf(col,lowercase=True,tokenizer=lambda s:[p.strip() for p in s.split(split) if p.strip()],
                  token_pattern=None, min_df=2, use_idf=False, binary=True)
    title=x.brief_title+' '+x.official_title.fillna('')
    med=title+' '+x.condition+' '+x.intervention
    criteria=x.criteria.fillna('')
    inclusion=criteria.str.split('(?i)exclusion criteria|exclusion:',n=1,regex=True).str[0]
    return {
        'title':bag(title,min_df=3),
        'med':bag(med,min_df=3),
        'summary':bag(x.brief_summaries.str[:3600],min_df=6),
        'criteria':bag(criteria.str[:5000],min_df=9,max_features=75000),
        'inc':bag(inclusion.str[:2000]+' '+x.population.fillna('').str[:1000],min_df=6),
        'details':bag(x.detailed_descriptions.str[:4000],min_df=10,max_features=50000),
        'baseline':bag(x.baseline_population,min_df=4,max_features=15000),
        'source':category(x.source), 'sponsors':category(x.sponsor),
        'conditions':category(x.condition), 'interventions':category(x.intervention),
        'sites':category(x.sites, ' '), 'country':category(x.site_locations),
        'mesh':bag(x.condition+' '+x.intervention,min_df=3),
    }


def combine(parts, weights, normalize_rows=True):
    h=sp.hstack([parts[k]*np.float32(v**.5) for k,v in weights.items()],format='csr')
    h.sort_indices()
    return normalize(h,copy=False) if normalize_rows else h


def gpu(a):
    return torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.float32)


def targets(g,e):
    sae=(g.serious.fillna(0)/e).clip(upper=1.2)
    death=(g.deaths/e).clip(upper=1)
    total=(g.y/e).clip(upper=1.8)
    has=death.notna()
    oth=(g.other/e).clip(upper=1.2)
    return pd.DataFrame(dict(sae=sae, sqs=np.sqrt(sae), logs=np.log1p(sae*60),
        p0=(sae==0)*1., p10=(sae>.1)*1., p30=(sae>.3)*1.,
        d=death, sqd=np.sqrt(death), dt=(death>.05).astype(float).where(has),
        new=np.sqrt(total.where(has)), sqa=np.sqrt(total),
        other=np.sqrt(oth), no_other=(oth==0)*1.,
        risk=(g.risk/e).clip(upper=1.5), highrisk=((g.risk/e)>1.15)*1.,
        n_death=has*1.),index=e.index)


def ridge_oof(A, Y, wt, folds, lam, iters=50):
    """Parallel multi-target sparse ridge via preconditioned CG. Each output
    has a mask, e.g. deaths are not reported in many older trials."""
    n = len(Y)
    a=A[:n]; t=a.T.tocsr(); tt=CSR(t); x=CSR(a)
    a2=CSR(t.multiply(t))
    y=gpu(Y.fillna(0).values)
    w=gpu((Y.notna().values*wt[:,None]))
    def fit(idx):
        w1=w.clone()
        if idx is not None: w1[idx]=0
        mu=(y*w1).sum(dim=0)/w1.sum(dim=0).clamp(min=1)
        d=1/((a2 @ w1)+lam)
        r=tt @ ((y-mu)*w1)
        b=torch.zeros_like(r)
        p=r*d; rn=(p*r).sum(dim=0)
        for i in range(iters):
            v=tt @ ((x @ p)*w1)+lam*p
            alpha=rn/((v*p).sum(dim=0)).clamp_min(1e-22)
            b+=p*alpha
            r-=v*alpha
            z=r*d
            rr=(r*z).sum(dim=0)
            p=z+p*(rr/rn.clamp_min(1e-22))
            rn=rr
        return b,mu
    pred=torch.empty_like(y)
    for idx in folds:
        b,mu=fit(idx)
        pred[idx]=((x @ b)+mu)[idx]
    b,mu=fit(None)
    v=(CSR(A[n:]) @ b)+mu
    return torch.cat([pred,v]).cpu().numpy()


def ridge_features(parts, g, e, seed=0, keys=None):
    n=len(g)
    Y=targets(g,e.iloc[:n])
    wt=(e.iloc[:n].to_numpy().clip(25,1600)/180)**.3
    folds=[k for _,k in KFold(5,shuffle=True,random_state=seed).split(Y)]
    weights={
        'med':(dict(med=1,inc=.25,summary=.25),.9),
        'text':(dict(title=1,summary=1,inc=1,criteria=1,details=.5,mesh=.75,source=.24,sites=.18,baseline=.32),.58),
        'mesh':(dict(mesh=1,conditions=1,interventions=.8),1.8),
        'crit':(dict(criteria=1,inc=.5),1.),
        'spon':(dict(source=1, sponsors=.5,sites=.55),2.5),
        'desc':(dict(summary=1,details=.45),1.),
        'base':(dict(baseline=1.),1.8),
    }
    out={}
    for name in (keys or weights):
        w,lam=weights[name]
        mat=combine(parts,w)
        pred=ridge_oof(mat,Y,wt,folds,lam)
        for j,k in enumerate(Y.columns):out['ridge_'+name+'_'+k]=pred[:,j]
    return pd.DataFrame(out,index=e.index)
