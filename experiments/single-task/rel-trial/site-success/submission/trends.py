"""Pharmaceutical R&D trends as of the forecast origin."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from pharma import INFO, CODE, MED


def canonical(xs,yr):
    out=[]
    for x in xs:
        if x in INFO and INFO[x][0] < yr:
            out.append(INFO[x][2])
        elif CODE.match(x) or MED.match(x):out.append(x)
    return list(dict.fromkeys(out))


def signatures(meds,t):
    # Maintain separate fields for the hypothesized lead agent and all drugs.
    a,b,c = [],[],[]
    for title,more in meds:
        top = canonical(title,t.year)
        aux = canonical(more,t.year)
        allwords = list(dict.fromkeys(top+aux))
        choose = top or aux
        a.append(choose[:1])
        # Prefer the newer agent over established comparators or background therapy.
        def rank(x):
            yr = INFO[x][0] if x in INFO and INFO[x][0]<t.year else t.year
            return (yr if not CODE.match(x) else yr-2)
        b.append([max(choose,key=rank)] if choose else [])
        c.append(allwords)
    return a,b,c


def sparse_groups(keys, base=None):
    if base is None:base = {}
    indices=[]; ptr=[0]
    for row in keys:
        indices.extend(base.setdefault(k,len(base)) for k in row)
        ptr.append(len(indices))
    return csr_matrix((np.ones(len(indices),np.float32),indices,ptr),shape=(len(keys),len(base)))


def lookup(M, src, age, features):
    # For single-valued keys, compute statistics for their complete neighborhoods,
    # not just the neighbors whose outcome qualified for the task.
    j = np.full(src.shape[0],M.shape[1],dtype=np.int32)
    j[src.nonzero()[0]] = src.indices
    def proj(col):
        ans=(M.T @ (col.astype(np.float32)))
        return np.append(ans,np.nan)[j]
    def span(col,earliest=False):
        a=np.full(M.shape[1]+1,-np.inf if earliest else np.inf)
        (np.maximum if earliest else np.minimum).at(a, M.indices, col[M.nonzero()[0]])
        a[~np.isfinite(a)]=np.nan
        return a[j]
    target=features['target'];pos=features['pos'];recent=age<=730; p3=features['p3']; main=features['main']
    n=proj(target); n3=proj(target&p3); c=proj(np.ones(len(age))); cp=proj(p3); r=proj(recent)
    out={'n':n,'count':c,'rate':(proj(pos)+1.2)/(n+3),'m':(proj(features['multi'])+.8)/(n+2),
         'rate3':(proj(pos&p3)+1.2)/(n3+2),'n3':n3,'p3':cp, 'p3_pct':(cp+1)/(c+4),
         'main':proj(main),'recent':r,'recent_frac':(r+1)/(c+2),'recent3':proj(recent&p3),
         'recent_main':proj(recent&main), 'recent_other':proj(recent&features['academic']),
         'first':span(age,True),'last':span(age), 'last3':span(np.where(p3,age,np.inf)),
         'first3':span(np.where(p3,age,-np.inf),True), 'report':proj(features['report']),
         'other':proj(features['academic']),'age_mean':proj(age)/c}
    return out


def trend_features(s,z,meds,ids,t):
    d=s.loc[s.start_date<=t];f=z.loc[d.index]
    age=(t-d.start_date).dt.days.to_numpy()
    ix = d.index.get_indexer(ids)
    goal = dict(target=(d.end<=t).to_numpy(),pos=((d.end<=t)&(d.y==1)).to_numpy(),
               p3=f.phase.ge(3).to_numpy(),main=((f.phase>=2)&(f.ind==1)&(f.randomized==1)).to_numpy(),
               academic=(f.ind==0).to_numpy(),multi=((d.end<=t)&(d.n>1)).to_numpy(),report=(d.report<=t).to_numpy())
    a,b,c = signatures(meds.loc[d.index],t)
    base={};mat=sparse_groups(c,base)
    out={}; keys={}
    for stem,x in [('first',a),('new',b)]:
        src=sparse_groups([x[i] for i in ix],base)
        stats=lookup(mat,src,age,goal)
        stats['span']=stats['first']-stats['last']
        stats['post']=age[ix]-stats['last']
        stats['pre']=stats['first']-age[ix]
        stats['post3']=age[ix]-stats['last3']
        stats['pre3']=stats['first3']-age[ix]
        stats['last_rel']=(stats['last']+100)/(age[ix]+100)
        stats['last3_rel']=(stats['last3']+100)/(age[ix]+100)
        # Include only a few stats on the secondary candidate drug.
        for k,v in stats.items():
            if stem=='new' and k not in ['count','p3','recent3','recent','last','post','pre','post3','n','rate','recent_other','last_rel']:continue
            out[stem+'_'+k]=v
        keys[stem]=src
    # Time-dependent comparisons with the focal trial. Sparse product on a
    # binary membership matrix, restricted to rows with drug mentions.
    graph=(keys['first'] @ mat.T).tocoo()
    ii,jj=graph.row,graph.col
    keep=(jj!=ix[ii]);ii,jj=ii[keep],jj[keep];orig=ix[ii]
    def total(x):return np.bincount(ii,weights=x,minlength=len(ix))
    cond=d.condition.fillna('').to_numpy();so=d.source.to_numpy()
    source=so[orig]==so[jj];same=(cond[orig]==cond[jj])&(cond[orig]!='')
    target=goal['target'][jj];pos=goal['pos'][jj];p3=goal['p3'][jj];main=goal['main'][jj]
    delta=age[orig]-age[jj]; after=delta>=180; before=delta<=-180
    for stem,mask in [('co',source),('dis',same)]:
        n=total(mask&target)
        out[stem+'_count']=total(mask)
        out[stem+'_n']=n
        out[stem+'_rate']=(total(mask&pos)+.9)/(n+2)
        out[stem+'_post']=total(mask&after)
        out[stem+'_post3']=total(mask&after&p3)
    out['npost']=total(after)
    out['npost3']=total(after&p3)
    out['npost_other']=total(after&~source)
    out['npre']=total(before)
    out['npre_main']=total(before&main)
    out['nparallel']=total((abs(delta)<180)&p3)
    out['nparallel_co']=total((abs(delta)<300)&source&main)
    out['parallel_success']=total((abs(delta)<300)&source&pos)
    out['parallel_fail']=total((abs(delta)<300)&source&target&~pos)
    out['npost_ratio']=(out['npost']+1)/(out['npre']+2)
    out['npost_accel']=(out['npost']+1)/(out['npre']+2)/(age[ix]+180)
    return pd.DataFrame(out,index=ids,dtype='float32').add_prefix('tr_')
