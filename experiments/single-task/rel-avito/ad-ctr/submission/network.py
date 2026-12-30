"""Posterior over log(CTR / prior). The median is the target for MAE."""
import numpy as np
import torch
from torch import nn
from scipy.stats import nbinom
import groups as g

GRID = np.linspace(-3.2, 3.2, 33)


def normalize(train, score, cols):
    x=train[cols].to_numpy(dtype=np.float32,copy=True)
    q=score[cols].to_numpy(dtype=np.float32,copy=True)
    # Fit the transform to the training data alone. Dampen long right tails.
    mag=np.nanmedian(np.abs(x),axis=0)
    scale=np.where(mag>0,mag,np.maximum(np.nanmean(np.abs(x),axis=0)*.5,1e-4))
    use=(np.nanmax(x,axis=0)>np.maximum(mag*5,1.0)) | (mag<.01)
    for a in [x,q]:
        a[:,use]=np.arcsinh(a[:,use]/scale[use]*2)
    avg=np.nanmean(x,axis=0)
    std=np.maximum(1e-6,np.nanstd(x,axis=0))
    def stdize(a):
        return np.nan_to_num((a-avg)/std,nan=0).clip(-4,4)
    return stdize(x),stdize(q)


def targets(tr, raw):
    """Histogram regression: fractional targets and actual clicks.

    Use a negative binomial as a smoothing model for the *training labels*.
    Integrate the loss over plausible positive click counts at each realized
    impression count. This transfers information from the many zero-click
    ad windows. The histogram mass is the weight in the training loss.
    """
    n=tr.y_n.to_numpy(dtype=float)
    mu=tr.y_obs.to_numpy()*tr.y_hat.to_numpy()
    r=5
    kk=np.arange(1,19)[None,:]
    pw=1-(r/(mu+r))**r
    w1=nbinom.pmf(kk,r,(r/(mu+r))[:,None])
    tail=np.maximum(0.,pw-w1.sum(1))
    ktail=np.maximum(kk.max()+1.,mu*1.12)
    vals=np.concatenate([kk/n[:,None],(ktail/n)[:,None],tr.y_ctr.values[:,None]],axis=1)
    weights=np.column_stack([w1*(1-raw),tail*(1-raw),raw*(tr.y_click>0)])
    vals=np.log(np.maximum(1e-8,vals))-np.log(tr.pre.values[:,None])
    ids=np.clip((vals-GRID[0])/(GRID[1]-GRID[0]),0,len(GRID)-1.001)
    b=ids.astype('int32')
    delta=ids-b
    offset=np.arange(len(tr))[:,None]*len(GRID)
    size=len(tr)*len(GRID)
    left=np.bincount((b+offset).ravel(),(weights*(1-delta)).ravel(),minlength=size)
    right=np.bincount((1+b+offset).ravel(),(weights*delta).ravel(),minlength=size)
    hist=(left+right).reshape(len(tr),len(GRID))
    # Auxiliary targets for *all* ads with at least one future impression
    base=tr.rate.fillna(16).values+2.
    reg=np.column_stack((np.log(n/base),np.log(2.4*tr.y_u/base),
                         np.log((mu+.0001)/n/.005),tr.y_kw,tr.y_top))
    return np.column_stack((reg,weights.sum(1),hist))


def one_net(x,q,y,grid,seed,epochs,batch=3072,h=128,drop=.3):
    torch.manual_seed(seed)
    m=nn.Sequential(nn.Linear(x.shape[1],h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,h),
                    nn.SiLU(),nn.Dropout(drop),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,6+len(GRID))).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.03,fused=True)
    curves=[]
    pts=[]
    base=-.8*torch.abs(grid)-.2*grid**2
    for ep in range(epochs):
        m.train()
        for b in torch.randperm(len(x),device=x.device).split(batch):
            v=y[b]
            yy=m(x[b])
            p=yy[:,5]
            logits=yy[:,6:]+base
            freq=v[:,6:]
            # Cross-entropy and ranked probability score for the distribution,
            # smoothed absolute loss for the point prediction.
            logp=logits.log_softmax(1)
            nll=-(freq*logp).sum(1)
            mad=((.09+(grid-p[:,None])**2).sqrt()*freq).sum(1)
            cdf=logp.exp().cumsum(1)
            crps=(v[:,5:6]*cdf**2-2*cdf*freq.cumsum(1)).mean(1)
            cost=((nll+2*mad+6*crps)*10).mean()+.45*torch.square(yy[:,:5]-v[:,:5]).mean()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            out=m(q)
            curves.append((out[:,6:]+base).softmax(1))
            pts.append(out[:,5])
    return torch.stack(curves).mean(0).cpu().numpy(),torch.stack(pts).mean(0).cpu().numpy()


def decode(hist):
    c=hist.cumsum(1)-.5*hist
    q=np.clip((c<.5).sum(1),1,len(GRID)-1)
    idx=np.arange(len(q))
    median=GRID[q-1]+(GRID[1]-GRID[0])*(.5-c[idx,q-1])/(c[idx,q]-c[idx,q-1]).clip(1e-5)
    return median,hist@GRID


def predict(tr,score,seed):
    torch.backends.cuda.matmul.allow_tf32=True
    compact=g.adset+g.camp+g.sel_act+'w1_top n1rate u1 dup_ud'.split()
    configs=[
        # features, raw fraction of target, epochs, number of seeds
        (g.full,.03,5,10),
        (g.full,.22,6,6),
        (g.broad+g.intensity+g.opset+g.camp,.10,5,6),
        (compact,.12,7,6),
        (g.sel_ad+g.sel_act+g.camp,.5,6,4),
    ]
    allpred=[]
    for i,(cols,raw,epochs,reps) in enumerate(configs):
        x,q=normalize(tr,score,cols)
        a=[torch.tensor(np.ascontiguousarray(m),dtype=torch.float32,device='cuda')
           for m in (x,q,targets(tr,raw),GRID)]
        trials=[one_net(*a,seed+100*i+j,epochs) for j in range(reps)]
        hist=np.mean([p[0] for p in trials],0)
        pt=np.mean([p[1] for p in trials],0)
        med,mn=decode(hist)
        allpred.append(.4*med+.5*pt+.1*mn)
        del a
    return score.pre.to_numpy()*np.exp(np.average(allpred,axis=0,weights=[3,2,2,2,1]))
