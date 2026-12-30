"""Small regularized neural classifiers for the engineered history features."""
import numpy as np
import torch
from torch import nn


def transform(Z,X):
    """Log and scale numeric columns only; location and scale from training."""
    cats=['agent','os','device','family','scap','sparlast','vcap','vparlast']
    cols=[k for k in Z.columns if k not in cats]
    z,x=[np.ascontiguousarray(q[cols].values,np.float32) for q in (Z,X)]
    z,x=np.log1p(np.maximum(z,0)),np.log1p(np.maximum(x,0))
    m=z.mean(axis=0,dtype=np.float64).astype('f')
    sd=np.maximum(.0001,z.std(axis=0,dtype=np.float64)).astype('f')
    z,x=(((a-m)/sd).clip(-4,4) for a in (z,x))
    return z,x


def get_targets(A):
    y=A.target_y.values
    y1=(y>0).astype(float);y2=(y>1).astype(float)
    targets=[y2,y1,np.minimum(5,y)/5]
    w=[.45,.35,.2]
    return np.column_stack(targets).astype('float32'),np.asarray(w,dtype='float32')


def train_mlp(z,x,y,tweights, seed=0,hidden=(192,96),drop=.45,ldrop=.2,lr=.002,
        batch=2048, epochs=(4,6), device='cuda',bn=False):
    torch.manual_seed(seed)
    def t(v):return torch.as_tensor(v,device=device,dtype=torch.float32)
    z,x,y,tw=t(z),t(x),t(y),t(tweights)
    n,d=z.shape
    model=[nn.Dropout(ldrop)]
    for h in hidden:
        model.append(nn.Linear(d,h))
        if bn:model.append(nn.BatchNorm1d(h))
        model.extend([nn.SiLU(),nn.Dropout(drop)])
        d=h
    model=nn.Sequential(*model,nn.Linear(d,y.shape[1])).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.03,fused=device=='cuda')
    bias=torch.logit(y.mean(0).clamp(.0001,.9999))
    taskw=tw/(y.mean(0)+.005)
    out={}
    for e in range(1,max(epochs)+1):
        model.train()
        for idx in torch.randperm(n,device=device).split(batch):
            if len(idx)<4:continue
            opt.zero_grad(set_to_none=True)
            f=model(z[idx])+bias
            obj=nn.functional.binary_cross_entropy_with_logits(f,y[idx],reduction='none')*taskw
            obj.sum(1).mean().backward()
            opt.step()
        if e in epochs:
            model.eval()
            with torch.no_grad():out[e]=(model(x)+bias).cpu().numpy()
    return out
