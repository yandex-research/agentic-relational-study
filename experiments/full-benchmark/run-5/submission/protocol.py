"""Cross-fitted kernel estimates of primary analyses in similar protocols."""
from common import *
import torch
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

def similarity_features(path,z,ids,n):
    info=pl.read_parquet(path/'texts.parquet').sort('nct_id')[ids]
    matrices=[]
    for key,cols,grams,max_df in [
          ('title','official_title brief_title',2,.32),('ind','txtcondition txtintervention',2,.60),
          ('summary','brief_summaries baseline_population',1,.13),('sponsor','source txtsponsors',2,.42),('eligibility','criteria',1,.07)]:
        seq=info.select(pl.concat_str([pl.col(c).fill_null('').str.slice(0,2000) for c in cols.split()],separator=' ')).to_series().to_list()
        tf=TfidfVectorizer(ngram_range=(1,grams),max_df=max_df,min_df=3,sublinear_tf=True,max_features=60000,dtype=np.float32)
        tf.fit(seq[:n]); matrices.append(tf.transform(seq))
    ind=pd.Index(ids)
    for rel in ['sites','intervention']:
        m=pl.read_parquet(path/(rel+'.parquet')).drop_nulls().unique().to_numpy()
        row=ind.get_indexer(m[:,0]);inc=row>=0
        a=sp.csr_matrix((np.ones(int(inc.sum()),'f'),(row[inc],m[inc,1])),shape=(len(ids),m[:,1].max()+1))
        matrices.append(normalize(a))
    # order-preserving univariate scaling, from the past labeled set only
    def tabular(cols):
        data=z.loc[ids,cols].to_numpy(dtype=np.float32)
        X=[]
        for v in data.T:
            x=v[:n][np.isfinite(v[:n])]
            if len(x)<20 or np.nanstd(x)<1.e-5:continue
            if len(np.unique(x))==2:
                x=(v>np.min(x)).astype(np.float32)
                X.append(x)
            else:
                ref=np.sort(x)
                a=(np.searchsorted(ref,v)+np.searchsorted(ref,v,side='right'))/len(ref)-1
                X.extend([np.where(np.isfinite(v),a,0),np.isnan(v)*.75])
        return torch.as_tensor(np.column_stack(X),device='cuda',dtype=torch.float32)
    design=[c for c in z.columns if c.startswith(('phase','allocation','intervention_model','primary_purpose','study_type','masking','enrollment_type','source_class','gender','agency','has_dmc','observational_model','is_fda','ind','nih'))]
    numerical='enrollment number_of_arms number_of_groups elapsed recruit recent exposure per_arm per_site nfac countries sponsors minimum_age maximum_age'.split()
    wording=[c for c in z.columns if c.startswith(('kw_','specific_','terms_','txtflag','criteria','base_')) or c.endswith('Len')]
    tables=[tabular(c) for c in [design,numerical,wording]]
    def pairwise(i,j):
        def dist(t):
            q=t[i:j];u=t[:n]
            out=(q*q).sum(1,keepdim=True)+(u*u).sum(1)[None,:]-2*(q@u.T)
            return out.clamp(min=0)/t.shape[1]
        d1,d2,d3=[dist(t) for t in tables]
        design=torch.exp(-d1*3.4-d2*.55)
        size=torch.exp(-d2*.9)
        style=torch.exp(-d3*1.7)
        sims=[torch.as_tensor((m[i:j]@m[:n].T).toarray(),device='cuda') for m in matrices]
        title,ind,summary,sponsor,criteria,sites,drug=sims
        text=.28*title+.19*summary+.20*ind+.13*criteria+.11*drug+.09*sponsor
        clinical=.26*title+.23*summary+.18*ind+.12*criteria+.11*drug+.1*sites
        meta=.36*design+.33*size+.31*style
        pooled=.28*clinical+.11*sponsor+.11*sites+.5*meta
        combined=.39*pooled+.28*text+.33*pooled*pooled
        return [combined,text,meta,(pooled+text)*.5]
    return pairwise

def fit(path,z,h,train,apply):
    # The first block contains all historically labeled studies. The
    # second is *all* open studies from the frozen database. Only the
    # first block determines design scaling, vocabulary and ridge weights.
    # Cross-fit within that block to get stacking features for training.
    ids=np.r_[np.where(train)[0],np.where(apply)[0]];n=int(train.sum())
    assert np.all(~(train & apply))
    # Any test passed, all tests passed, mixed evidence, number of tests
    y=h.loc[train,['outcome','success','tests']].astype('float32').to_numpy()
    y=np.column_stack([y[:,0],y[:,1],y[:,0]-y[:,1],np.log(y[:,2])])
    y=torch.tensor(y,device='cuda')
    torch.set_num_threads(3)
    log('protocol kernels',n,len(ids))
    sim=similarity_features(path,z,ids,n)
    log('text ready')
    Ks=[torch.empty((n,n),device='cuda') for _ in range(4)]
    for i in range(0,n,2048):
        end=min(i+2048,n)
        for K,m in zip(Ks,sim(i,end)):K[i:end]=m
    fields=['any','all','mixed','tests']
    folds=torch.tensor(np.random.default_rng(SEED+76).integers(0,5,len(h))[train],device='cuda')
    alpha=[1.45,3.,.78]
    def weights(K,t,j):
        A=K[t][:,t];a=y[t].mean(0);A.diagonal().add_(alpha[j]);w=torch.linalg.solve(A,y[t]-a)
        return a,w
    def mode(k,Y):
        s,ix=k.topk(25,1); target=Y[ix]
        maxval=s[:,0:1]
        out=[maxval,s[:,4:5],s[:,24:25]]
        for r in [6.,20.]:
            p=torch.softmax(s*r,1)
            score=(p[:,:,None]*target).sum(1)
            out.extend([score,p[:,0:1]])
        return torch.cat(out,1)
    def apply_kernel(ks,t,pars):
        m=[k@w+a for k,(a,w) in zip(ks,pars)]
        m.append(mode(ks[-1],y[t]));return torch.cat(m,1)
    out=np.full((len(z),25),np.nan,dtype='float32')
    for k in range(5):
        t=(folds!=k);params=[weights(K,t,j) for j,K in enumerate(Ks[:3])]
        out[ids[:n][(~t).cpu().numpy()]]=apply_kernel([K[~t][:,t] for K in Ks],t,params).cpu().numpy()
    all_train=torch.ones(n,dtype=torch.bool,device='cuda');params=[weights(K,all_train,j) for j,K in enumerate(Ks[:3])]
    del Ks
    log('solved')
    for i in range(n,len(ids),2048):
        end=min(i+2048,len(ids));out[ids[i:end]]=apply_kernel(sim(i,end),all_train,params).cpu().numpy()
    names=[s+f for s in ['rk_','textk_','metak_'] for f in fields]+['nearest','fifth','nbr25']+[str(s)+f for s in ['smooth_','sharp_'] for f in fields+['max']]
    return pd.DataFrame(out,columns=names)
