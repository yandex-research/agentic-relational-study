"""Multi-task conditional event rate distributions."""
import numpy as np
import torch
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.model_selection import KFold
from torch import nn
import torch.nn.functional as F

# More resolution near 0 and in the region of pharmaceutical and device trials.
THRESH = np.array([.0001,.001,.002,.004,.007,.01,.015,.022,.03,.04,.055,.07,.09,.11,.14,.17,.205,.25,.30,.36,.43,.50,.57,.65,.73,.81,.9,1.,1.1,1.2,1.3,1.45,1.65,1.9],dtype=np.float32)


def asgpu(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')


def labels(g, e, power=.25):
    r=g.y/e
    sae=g.serious.fillna(0)/e
    d=g.deaths/e
    oth=g.other/e
    y=np.stack([r.where(g.deaths.notna()),sae,d,oth],axis=1).astype('float32')
    w=np.isfinite(y)*np.array([1.7,1.,1.,.28])
    # Modest rather than full enrollment weighting; avoid fitting to the
    # handful of extreme-sized studies.
    w*=np.power(e.values.clip(20,2200)/200,power)[:,None]
    y=np.nan_to_num(y,nan=0.).clip(0,2)
    t=THRESH[None,None,:]
    target=(y[:,:,None]>t)*1.+.5*(y[:,:,None]==t)
    return asgpu(target),asgpu(w)


def matrix(z,n):
    v=z.copy()
    v=v.astype(np.float32)
    # Log and square root maps for long-tailed nonnegative metadata.
    for key in v.columns:
        t=v[key].iloc[:n]
        if key.startswith(('ridge_', 'knn_')):continue
        if key in ['min_age','max_age','mid_age','age_range','start','year']:continue
        if t.min()>=0 and t.max()>=5:
            v[key]=np.log1p(v[key])
        elif key in ('expected_rate','total_prior','reg_prior','s_prior','d_prior','d_hazard','s_hazard'):
            v[key]=np.sqrt(v[key])
    a=v.to_numpy(dtype=np.float32,copy=True)
    est=a[:n]
    mu=est.mean(axis=0,dtype=np.float64)
    sd=est.std(axis=0,dtype=np.float64)
    a-=mu
    # Limit influence of rare binary features. Deduplicate correlated groups
    # in the hidden layer via a smaller scale on the ridge predictions.
    m=np.where((v.iloc[:n].min()>=0)&(v.iloc[:n].max()==1),.43,.008)
    a/=np.maximum(sd,m)
    a=a.clip(-4,4)
    for j,key in enumerate(v.columns):
        if key.startswith(('ridge_', 'knn_')):a[:,j]*=.54
    return a


def quantiles(p,q=.5):
    # Turn exceedance probabilities into a rate quantile, interpolating
    # between thresholds. Very small values correspond to zero events.
    T=np.r_[THRESH,2.1]
    s=np.minimum.accumulate(p,axis=-1)
    j=(s>1-q).sum(-1)
    ext=np.concatenate([np.ones_like(s[...,:1]),s,np.zeros_like(s[...,:1])],axis=-1)
    lo=np.take_along_axis(ext,j[...,None],axis=-1)[...,0]
    hi=np.take_along_axis(ext,(j+1)[...,None],axis=-1)[...,0]
    r=(lo-(1-q))/(lo-hi+1.e-10)
    return np.where(j==0,0.,T[j-1]*(1-r)+T[j]*r)


def dense_bags(parts, n):
    groups=[('med',.9,18),('summary',.7,30),('inc',.7,35),('criteria',.85,45),('details',.4,60),('baseline',.4,10),
            ('conditions',.35,6),('interventions',.4,5),('source',.5,4),('sites',.35,15)]
    mats=[]
    for key,wt,freq in groups:
        r=parts[key]
        keep=r[:n].getnnz(axis=0)>=freq
        a=normalize(r[:,keep].tocsr(),copy=False)
        mats.append(a*np.float32(wt**.5))
    a=sp.hstack(mats,format='coo')
    nc=((a.shape[1]+127)//128)*128
    v=torch.zeros((a.shape[0],nc),device='cuda',dtype=torch.float16)
    v[torch.as_tensor(a.row,device='cuda'),torch.as_tensor(a.col,device='cuda')]=torch.as_tensor(a.data,dtype=torch.float16,device='cuda')
    return v


class Predictor(nn.Module):
    def __init__(self,m,words,aux,drop,dp):
        super().__init__()
        self.dp=dp
        if words:
            self.project=nn.Linear(words,64,bias=False)
            self.project.weight.data.normal_(0,.024)
            self.scale=nn.BatchNorm1d(64)
        self.dense=nn.Sequential(nn.Dropout(.07),nn.Linear(m,256,bias=False),nn.BatchNorm1d(256),nn.SiLU())
        self.end=nn.Sequential(nn.Dropout(drop),nn.Linear(320 if words else 256,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),
                               nn.Dropout(drop),nn.Linear(256,128),nn.BatchNorm1d(128),nn.SiLU(),
                               nn.Dropout(drop/1.5),nn.Linear(128,len(THRESH)*4+aux))

    def forward(self,x,w):
        a=self.dense(x)
        if w is None:
            return self.end(a)
        z=F.linear(F.dropout(w,self.dp,training=self.training),self.project.weight.half()).float()
        b=F.silu(self.scale(z))
        return self.end(torch.cat([a,b],-1))


def fit_one(a,words,y,aux,w,tr,va,seed,epochs=11,bs=512,drop=.42,dp=.58):
    torch.manual_seed(seed)
    use_text=words is not None
    n_aux=0 if aux is None else aux.size(1)
    net=Predictor(a.shape[1],words.size(1) if use_text else 0,n_aux,drop,dp).cuda()
    params=[{'params':[p for k,p in net.named_parameters() if 'project' not in k]}]
    if use_text:
        params.append({'params':net.project.parameters(),'lr':.0014,'weight_decay':.4})
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.05,fused=True)
    tr=torch.as_tensor(tr,device='cuda')
    count=len(va)
    va=torch.as_tensor(np.pad(va, (0,(-count)%1024)),device='cuda')
    outs=[]
    for epoch in range(1,epochs+1):
        net.train()
        for ix in tr[torch.randperm(len(tr),device='cuda')].split(bs):
            if len(ix)<8:continue
            opt.zero_grad(set_to_none=True)
            pred=net(a[ix],words.index_select(0,ix) if use_text else None)
            main=pred[:,:len(THRESH)*4].view(len(ix),4,-1)
            closs=(F.binary_cross_entropy_with_logits(main,y[ix],reduction='none').mean(2)*w[ix]).mean()
            loss=closs
            if n_aux:
                loss=loss+.16*F.binary_cross_entropy_with_logits(pred[:,len(THRESH)*4:],aux[ix])
            loss.backward()
            opt.step()
        if epoch in ((6,8,11) if use_text else (12,16,20)):
            net.eval()
            with torch.no_grad():
                out=torch.cat([net(a[ix],words.index_select(0,ix) if use_text else None).sigmoid() for ix in va.split(1024)])
                outs.append(out[:count])
    return torch.stack(outs).mean(0).cpu().numpy()


def make_meta(f,g,aux,parts,seed=0,nfold=5,reps=2):
    """Cross-fitted clinical text model. The auxiliary targets are known
    outcomes from history and only enter the loss on training examples."""
    torch.backends.cuda.matmul.allow_tf32=True
    n=len(g)
    e=f.enroll
    aux=aux.loc[g.index].copy()
    aux['no_monitor']=(g.risk.fillna(0)<e.iloc[:n]*.5)*1.
    aux['extra_period']=(g.risk.fillna(0)>e.iloc[:n]*1.15)*1.
    aux['report_d']=g.deaths.notna()*1.
    aux[['months','primary','duration','outcome_n']]=aux[['months','primary','duration','outcome_n']]/5.
    a=asgpu(matrix(f,n))
    y,w=labels(g,e.iloc[:n],power=.28)
    t=asgpu(aux.clip(0,1).to_numpy())
    r=np.zeros((len(f),len(THRESH)*4+aux.shape[1]),np.float32)
    ii=np.arange(n,len(f))
    words=dense_bags(parts,n)
    for i,(tr,va) in enumerate(KFold(nfold,shuffle=True,random_state=seed+169).split(g)):
        for j in range(reps):
            out=fit_one(a,words,y,t,w,tr,np.concatenate([va,ii]),seed+11*i+j,dp=.58 if j%2==0 else .45)
            r[va]+=out[:len(va)]/reps
            r[n:]+=out[len(va):]/(nfold*reps)
    vals={}
    for j,k in enumerate(['y','s','d','o']):
        p=r[:,j*len(THRESH):(j+1)*len(THRESH)]
        vals['nn_'+k+'_q50']=quantiles(p)
        vals['nn_'+k+'_q25']=quantiles(p,.25)
        vals['nn_'+k+'_q75']=quantiles(p,.75)
        vals['nn_'+k+'_avg']=(p*np.diff(np.r_[0.,THRESH])).sum(-1)
        vals['nn_'+k+'_any']=p[:,0]
        vals['nn_'+k+'_10']=p[:,12]
        vals['nn_'+k+'_high']=p[:,21]
    for i,key in enumerate(aux.columns):vals['nn_'+key]=r[:,len(THRESH)*4+i]
    return pd.DataFrame(vals,index=f.index,dtype='float32')


def dense_model(f,g,seed,reps=8):
    """Companion model on dense features. Ensemble probability curves before
    interpolation. Use both the joint and component median heads."""
    n=len(g)
    a=asgpu(matrix(f,n))
    y,w=labels(g,f.enroll.iloc[:n],power=.35)
    tr,va=np.arange(n),np.arange(n,len(f))
    predictions=[]
    for i in range(reps):
        predictions.append(fit_one(a,None,y,None,w,tr,va,seed+i,epochs=20,drop=.45))
    p=np.mean(predictions,axis=0).reshape(len(va),4,-1)
    med=quantiles(p)
    return (.7*med[:,0]+.3*(med[:,1]+med[:,2]))*f.enroll.iloc[n:].to_numpy()
