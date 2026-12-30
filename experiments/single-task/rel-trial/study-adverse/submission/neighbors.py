"""Local estimates from similar historical trials."""
import numpy as np
import pandas as pd
import torch
from text import targets


WEIGHTS = dict(title=.65, med=.45, mesh=.32, conditions=.12, summary=.75, inc=.5, criteria=.5, details=.37)


def neighbors(parts,n,kw=WEIGHTS,k=256):
    # Block the feature dimension so that the sparse input need not be
    # densified all at once. The right operand always contains training only.
    nr=next(iter(parts.values())).shape[0]
    # Fixed block shapes even if the number of predictions changes.
    padded=((nr+4095)//4096)*4096
    sims=torch.zeros((padded,n),dtype=torch.float32,device='cuda')
    norm=torch.zeros((nr,),dtype=torch.float32,device='cuda')
    for key,w in kw.items():
        x=parts[key].tocsc()
        for off in range(0,x.shape[1],8192):
            c=x[:,off:off+8192].tocoo()
            a=torch.zeros((padded,c.shape[1]),dtype=torch.float16,device='cuda')
            a[torch.tensor(c.row,device='cuda'),torch.tensor(c.col,device='cuda')]=torch.tensor(c.data,device='cuda',dtype=torch.float16)
            # Keep GEMMs small enough for a single allocation on older GPUs.
            for i in range(0,nr,4096):
                sims[i:i+4096].add_(a[i:i+4096]@a[:n].T,alpha=w)
            del a
        norm+=torch.tensor(x.getnnz(axis=1)>0,device='cuda')*w
    sims=sims[:nr]
    sims.diagonal().fill_(-1.)
    norm=norm.clamp_min(.01).rsqrt()
    sims*=norm[None,:n]
    sims*=norm[:,None]
    val,ids=sims.topk(k,dim=1,sorted=True)
    return val.cpu().numpy(),ids.cpu().numpy()


def get_nn_features(x,f,g,pre):
    n=len(g)
    sim,ids=pre
    e=f.enroll
    Y=targets(g,e.iloc[:n]); Y=Y.astype('float32')
    Y['years']=f.study_age;Y['e']=np.log(e);Y['era']=f.regime
    y=Y.to_numpy(dtype=np.float32)
    index=np.arange(len(sim))[:,None]
    def diff(a,maxval=2):
        return np.abs(a[:,None]-a[ids]).clip(max=maxval)
    diff_source=diff(x.source.map({s:i for i,s in enumerate(x.source.iloc[:n].unique())}).fillna(-1).values,1)
    diff_yr=diff(np.log(f.study_age.values+.65))
    diff_e=diff(np.log(f.enroll.values))
    diff_sites=diff(np.log(f.num_facility.values+1))
    cost=.29*diff(f.industry.values)+.34*diff_yr+.14*diff_e+.24*diff_source+.13*diff_sites+.38*diff(f.drug.values)+.37*diff(f.interventional.values)
    sc=(.08+sim)*np.exp(-.55*cost)
    out={}
    for typ,score in [('raw',sim),('meta',sc)]:
        # Weighted pooling. Largest weights on very similar sister studies.
        prefix='knn_'+typ+'_'
        ii=(-score).argsort(axis=1,kind='stable')[:,:40]
        sub=ids[index,ii]
        s=score[index,ii]
        val=y[sub]
        w=((s+.02)/(s[:,0:1]+.02))**3.8
        w*=np.exp(np.clip(6*(s-s[:,0:1]),-6,0))
        ag=(np.nansum(val*w[:,:,None],axis=1)/(np.isfinite(val)*w[:,:,None]).sum(axis=1).clip(min=1e-6))
        out[prefix+'sim']=s[:,0];out[prefix+'sim5']=s[:,4];out[prefix+'sim40']=s[:,-1]
        out[prefix+'wsum']=w.sum(1)
        for j,key in enumerate(Y.columns):out[prefix+key]=ag[:,j]
        if typ=='meta':
            for k in ['d','sqs','sqa','years','e','era','other']:
                out['knn_1_'+k]=Y[k].values[sub[:,0]]
            out['knn_1_diff_source']=diff_source[index[:,0],ii[:,0]]
            out['knn_1_diff_duration']=diff_yr[index[:,0],ii[:,0]]
            out['knn_1_diff_enroll']=diff_e[index[:,0],ii[:,0]]
    return pd.DataFrame(out,index=f.index,dtype='float32').fillna(-.1)
