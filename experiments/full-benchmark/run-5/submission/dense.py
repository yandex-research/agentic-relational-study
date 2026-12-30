"""Dense tabular nets; quantile preprocessing fitted only on training examples."""
from common import *
import torch
from torch import nn
import torch.nn.functional as F
import gc
DEVICE='cuda'

def tensor(a):return torch.as_tensor(np.asarray(a),dtype=torch.float32,device=DEVICE)

def transform(x,z):
    # Normal scores, with midrank for ties. For skewed data we keep the tail
    # more spread out than a uniform CDF transform would. NaNs have a distinct
    # code. Search independently for each value in the fixed empirical CDF.
    rng=np.random.default_rng(SEED+170)
    def take(m):
        if isinstance(m,pl.DataFrame):return to_np(m)
        return np.asarray(m,dtype='float32')
    x=take(x);z=take(z)
    s=x[rng.choice(len(x),min(len(x),65000),replace=False)]
    ref=tensor(s).T.contiguous()
    count=(~torch.isnan(ref)).sum(1,keepdim=True).clamp(min=1)
    ref=torch.nan_to_num(ref,nan=1e28).sort(1).values.contiguous()
    def cv(m):
        out=torch.empty(m.shape,dtype=torch.float32,device=DEVICE)
        for i in range(0,len(m),32768):
            v=tensor(m[i:i+32768]).T.contiguous()
            lo=torch.searchsorted(ref,v,out_int32=True)
            hi=torch.searchsorted(ref,v,right=True,out_int32=True)
            p=((lo+hi+1)*.5/(count+1)).clamp(1e-5,1-1e-5)
            y=torch.special.ndtri(p)
            out[i:i+32768]=torch.where(torch.isnan(v),-2.8,y).T
        return out
    return cv(x),cv(z)

class MLP(nn.Module):
    def __init__(self,num,outputs,dim,drop):
        super().__init__()
        seq=[]
        for i,d in enumerate([dim,dim,dim//2]):
            seq.extend([nn.Linear(num,d,bias=False),nn.BatchNorm1d(d),nn.SiLU(),nn.Dropout(drop)])
            num=d
        self.net=nn.Sequential(*seq,nn.Linear(num,outputs))
    def forward(self,x):return self.net(x)

def fit(x,y,z,weight=None,loss='binary',epochs=10,seeds=2,batch=4096,dim=384,dropout=.18,lr=.003,evalfn=None):
    """y can be a matrix of tail probability targets: a distributional fit."""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    X,Z=transform(x,z)
    Y=tensor(y).reshape(len(y),-1)
    W=tensor(weight).reshape(-1,1) if weight is not None else torch.ones_like(Y[:,:1])
    W=W/W.mean()
    log('network training',loss,X.shape,Y.shape)
    if loss=='binary':
        # emphasize the first threshold (churn) in multi-output models
        freq=(Y*W).mean(0).clip(.0005,.9995)
        colweight=(.03+freq*(1-freq)).pow(-.33)
        if Y.size(1)>1: colweight[0]*=min(Y.size(1)/3,12)
    preds=[]
    for i in range(seeds):
        torch.manual_seed(SEED+101+i)
        m=MLP(X.shape[1],Y.shape[1],dim,dropout).to(DEVICE)
        opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.025,fused=True)
        num=len(X)//batch
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=epochs*num,pct_start=.1,div_factor=8,final_div_factor=10)
        for ep in range(epochs):
            m.train()
            for k in torch.randperm(len(X),device=DEVICE)[:batch*num].view(num,batch):
                opt.zero_grad(set_to_none=True)
                pred=m(X[k])
                if loss=='binary': err=F.binary_cross_entropy_with_logits(pred,Y[k],reduction='none')*colweight
                elif loss=='mae':err=(pred-Y[k]).abs()
                elif loss=='smooth':err=F.smooth_l1_loss(pred,Y[k],beta=.08,reduction='none')
                else:err=(pred-Y[k])**2
                obj=(err*W[k]).mean()
                obj.backward()
                opt.step();sched.step()
            if (VAL and evalfn and (ep+1)%3==0) or ep==epochs-1:
                m.eval()
                with torch.no_grad():
                    out=torch.cat([m(b) for b in Z.split(8192)])
                    if loss=='binary':out=torch.sigmoid(out)
                    out=out.cpu().numpy()
                    if VAL and evalfn:evalfn(out,f'seed{i} epoch{ep+1}')
        preds.append(out)
        del m,opt,sched
    del X,Z,W,Y
    gc.collect();torch.cuda.empty_cache()
    pred=np.mean(preds,axis=0)
    return pred.ravel() if pred.shape[1]==1 else pred
