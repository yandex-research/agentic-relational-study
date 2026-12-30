"""Transfer from prior outcomes of trials described in similar language."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
from sklearn.preprocessing import normalize


def corpus(s,kind):
    if kind=='title':
        x = s.brief_title.fillna('')+' ; '+s.official_title.fillna('')
    elif kind=='summary':
        x = s.brief_summaries.str[:1050].fillna('')+' ; '+s.brief_title.fillna('')
    elif kind=='criteria':
        x = s.criteria.fillna('').str[:1100]
    elif kind=='base':x = s.baseline_population.fillna('')
    elif kind=='mesh':
        x = s.condition+' ; '+s.intervention
    return x.str.lower().str.replace(r'\b([a-z]{2,5})[- ](\d{3,})\b',r'\1\2',regex=True)


def nearest_rows(D, vals, source, src, start, dates, keep_count=12):
    # D is a small block of query x reference similarities.
    k = min(keep_count, D.shape[1])
    idx = np.argpartition(-D,k-1,axis=1)[:,:k]
    ii = np.arange(len(D))[:,None]
    idx = idx[ii,np.argsort(-D[ii,idx])]
    score = D[ii,idx]
    same = src[idx]==source[:,None]
    weight = score**3
    ss = score*same
    out = {'similarity':score[:,0],'similarity3':score[:,2],'similarity12':score[:,-1],
           'strength':weight.sum(1),'same_n':same.sum(1),'same_max':ss.max(1),
           'gap':np.abs(dates[idx[:,0]]-start),'simpos':np.where(vals['y'][idx]==1,score,0).max(1),
           'simneg':np.where(vals['y'][idx]==0,score,0).max(1)}
    out['adv']=out['simpos']-out['simneg']
    for key,v in vals.items():
        a=v[idx]
        out['knn_'+key]=(a*weight).sum(1)/(weight.sum(1)+1.e-9)
        if key=='y':
            out['smooth'] = ((a-.44)*weight).sum(1)/(weight.sum(1)+.1)
            out['same_rate'] = ((a-.44)*weight*same).sum(1)/((weight*same).sum(1)+.1)
            out['top1'] = a[:,0]
    return out


def text_features(s,z,ids,t):
    prior=s[(s.end<=t)]
    # Most trial efficacy signal and relevance to this task is in multi-site
    # trials. The rarest small studies do not need a full similarity search.
    ref_ids=prior.index
    ix=s.loc[ids]
    mask=(ix.nfac>=3) | ix.baseline_population.notna() | ((ix.source_class=='INDUSTRY') & (ix.nfac>0))
    d=ix[mask]
    y=prior.y.to_numpy()
    w=np.power(prior.nfac.clip(1,80).to_numpy(),.22);w/=w.mean()
    sizes=prior.nfac.to_numpy()
    values={'y':y, 'multi':(prior.n>1).to_numpy().astype(float), 'ind':z.ind.loc[ref_ids].to_numpy(),
               'age':(prior.end-prior.start_date).dt.days.to_numpy(), 'phase':z.p3.loc[ref_ids].to_numpy(),
               'size':np.log1p(sizes), 'pvalue':np.log10(prior.p.to_numpy().clip(.0001,1))}
    dates=(prior.start_date-t).dt.days.to_numpy();src=prior.source.to_numpy()
    def neighbors(M,Q,full=True):
        fields=values if full else {'y':y,'multi':values['multi']}
        out=[]
        for i in range(0,len(d),384):
            du=d.iloc[i:i+384]
            arr=(Q[i:i+384] @ M.T).toarray()
            u=nearest_rows(arr,fields,du.source.to_numpy(),src,(du.start_date-t).dt.days.to_numpy(),dates)
            if not full:u={k:v for k,v in u.items() if k in ['adv','similarity','knn_y','smooth','same_rate','knn_multi']}
            out.append(pd.DataFrame(u,index=du.index))
        return pd.concat(out)
    frames=[]
    allm,allq=[],[]
    for kind,scale in [('title',.95),('summary',.72),('base',.40),('criteria',.60),('mesh',.68)]:
        vec=TfidfVectorizer(ngram_range=(1,2),min_df=1 if kind in ['title','mesh'] else 2, sublinear_tf=True,
                strip_accents='unicode',max_df=.24,dtype=np.float32)
        m=vec.fit_transform(corpus(prior,kind));q=vec.transform(corpus(d,kind))
        allm.append(m*scale);allq.append(q*scale)
        clf=LogisticRegression(random_state=0,C=4,max_iter=150,tol=.0002,solver='liblinear').fit(m,y,sample_weight=w)
        f=pd.DataFrame({kind+'_lr':clf.decision_function(q)},index=d.index)
        if kind in ['title','base','mesh']:
            f=f.join(neighbors(m,q,False).add_prefix(kind+'_'))
        frames.append(f)
    m=normalize(hstack(allm).tocsr());q=normalize(hstack(allq).tocsr())
    f=neighbors(m,q)
    for c in [2,16]:
        clf=LogisticRegression(random_state=0,C=c,max_iter=200,tol=.0002,solver='liblinear').fit(m,y,sample_weight=w)
        f[f'lr{c}']=clf.decision_function(q)
    for key,subtarget in [('multi',(prior.n>1).to_numpy()),('primarypos',(prior.p<.001).to_numpy())]:
        clf=LogisticRegression(random_state=0,C=4,solver='liblinear',max_iter=150,tol=.0002).fit(m,subtarget,sample_weight=w)
        f[f'lr_{key}']=clf.decision_function(q)
    frames.append(f)
    return pd.concat(frames,axis=1).reindex(ids).astype('float32').add_prefix('txt_')
