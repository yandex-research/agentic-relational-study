"""Discrete-time return model with right censoring and competing risks."""
from dataclasses import dataclass
import gc
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from bagnet import BagNetwork

# An interval is (previous endpoint, current endpoint].
BINS = [7,14,22,31,46,61,76,91]


@dataclass(frozen=True)
class Model:
    seed: int
    kernel: str = 'activity'
    bags: int = 8
    bins: int = 0
    norm: str = 'none'
    width: int = 256
    depth: int = 3
    drop: float = .14
    epochs: int = 7
    lr: float = .002
    weight_decay: float = .05
    date_decay: float = 0.
    batch: int = 4096
    nlast: int = 2


class Normalizer:
    """Approximate empirical Gaussianization. Ties are mapped to mid-ranks."""
    def __init__(self,x):
        # Only called with training features. Also transforms them in place.
        sample=x[torch.randint(len(x),(65536,),device='cuda')].T.contiguous()
        self.bins=sample.sort(dim=1).values[:,::32].contiguous()
        self.ranks(x)
        sd,self.center=torch.std_mean(x[::8],dim=0)
        self.scale=sd.clamp_min(.25)
        self.standardize(x)

    def ranks(self,x):
        for block in x.split(131072):
            v=block.T.contiguous()
            left=torch.searchsorted(self.bins,v,out_int32=True)
            right=torch.searchsorted(self.bins,v,right=True,out_int32=True)
            q=(left+right)*(1./(2*self.bins.shape[1]))
            block.copy_((torch.erfinv((2*q-1).clamp_(-.999,.999))*1.414214).T)

    def standardize(self,x):
        x.sub_(self.center).div_(self.scale).clamp_(-4.5,4.5)

    def apply(self,x):
        self.ranks(x)
        self.standardize(x)


def return_types(reviews):
    """Auxiliary labels only, not features.

    Split observed returns by whether the first day of reviewing includes a
    book with a local audience in the customer graph. This allows different
    hazard functions for different types of reviewing. Uses only the training
    database through the forecast cutoff.
    """
    pid=reviews['pid'].to_numpy().astype('i')
    uid=reviews['uid'].to_numpy().astype('i')
    order=np.lexsort((uid,pid))
    p=pid[order]; u=uid[order]
    different=np.r_[True,p[1:]!=p[:-1]]
    # Within a book, consider distance to nearest customer key, and whether
    # the distance from the customer to the upper endpoint is small relative
    # to the number of people in this part of the audience.
    mx=np.maximum.reduceat(u,np.flatnonzero(different))
    pop=np.bincount(pid)
    upper_mass=np.cumsum(pop,dtype='i')[p]-np.arange(len(p),dtype='i')
    local=np.repeat(mx,pop[pop>0])-u<=upper_mass*4
    near=(~different[1:])&((u[1:]-u[:-1])<=5)
    local[:-1]|=near
    local[1:]|=near
    flag=np.empty_like(local)
    flag[order]=local
    t=reviews['day'].to_numpy()
    start=np.r_[True,(t[1:]!=t[:-1])|(uid[1:]!=uid[:-1])]
    q=np.flatnonzero(start)
    flag[q]=np.logical_or.reduceat(flag,q)
    return torch.as_tensor(flag,device='cuda')


class Followup:
    def __init__(self,train,db,end,offsets):
        assert train.is_train
        # First record not in the features. The reviews are sorted by customer,
        # then by date. This is equivalent to looking up the next session.
        info=train.info
        rv=db['Review']
        day=torch.tensor(rv['day'].to_numpy(),device='cuda',dtype=torch.int32)
        off=torch.as_tensor(offsets,device='cuda')
        pos=off[info[:,0]]+info[:,2]
        idx=pos.clamp_max(len(day)-1)
        lag=torch.where(pos<off[info[:,0]+1],day[idx]-info[:,1],10000)
        assert torch.all(lag>0)
        # Check against the independently generated binary labels.
        assert torch.all(train.y.eq((lag>(end-info[:,1]).clamp_max(91)).float()))
        self.cause=return_types(rv)[idx]
        endpoints=torch.tensor(BINS,dtype=torch.int32,device='cuda')[None,:]
        self.known=(end-info[:,1:2])>=endpoints
        survived=lag[:,None]>endpoints
        self.at_risk=self.known&F.pad(survived[:,:-1],(1,0),value=True)
        self.labels=survived.float()

    def loss(self,raw,idx):
        # Shapes: examples x network members x intervals. Censored intervals
        # receive no gradient. All targets are known when prediction begins.
        surv=self.labels[idx,None,:]
        mask=self.known[idx,None,:]
        risk=self.at_risk[idx,None,:]
        # In each bin we first predict P(no type A return), then
        # P(no type B return | no type A). Their product is P(no return).
        x,z=(raw+3.25).chunk(2,dim=-1)
        no_a=torch.where(self.cause[idx,None,None],surv,1.)
        nll=((F.softplus(x)-no_a*x+(F.softplus(z)-surv*z)*no_a)*risk).sum(-1)
        log_survival=-(F.softplus(-x)+F.softplus(-z)).cumsum(-1)
        log_cdf=torch.log((-torch.expm1(log_survival)).clamp_min(1.e-7))
        bce=-(surv*log_survival+(1-surv)*log_cdf)*mask
        # Add a cumulative loss with extra weight on the 91-day horizon.
        composite=.25*nll+(.4*bce.mean(-1)+.6*bce[:,:,-1])
        return composite.mean(1)


def fit_model(cfg,train,follow,seed):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        states=_train(cfg,train,follow,seed)
    stream.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return states


def _train(cfg,train,follow,seed):
    print('Fitting',cfg,flush=True)
    tick=time.time()
    torch.manual_seed(seed+cfg.seed)
    train.choose(cfg.kernel)
    model=BagNetwork(cfg,train).cuda()
    lr=torch.tensor(cfg.lr,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg.weight_decay,capturable=True,fused=True)
    batch=cfg.batch
    steps=train.n//batch
    weights=((train.info[:,1]-train.dates[0])*(cfg.date_decay/91.)).exp()
    weights/=weights.mean()

    def update(idx):
        opt.zero_grad(set_to_none=True)
        logits=model(train,idx)
        loss=follow.loss(logits,idx)
        loss=(loss*weights[idx]).mean()
        loss.backward()
        opt.step()
        return loss.detach()

    # Replay a fixed-shape step for speed. The indices, dropout masks, and
    # optimizer learning rate still change on every iteration.
    graph=None
    buf=torch.empty(batch,dtype=torch.long,device='cuda')
    states=[]
    for ep in range(cfg.epochs):
        order=torch.randperm(train.n,device='cuda')[:steps*batch].view(steps,batch)
        ep_loss=torch.zeros((),device='cuda')
        for k in range(steps):
            step=k+ep*steps
            x=step/(steps*cfg.epochs)
            factor=.2+.8*min(1,x/.05) if x<=.45 else .15+.85*math.cos((x-.45)*math.pi/1.1)**2
            lr.fill_(cfg.lr*factor)
            if step==10:
                graph=torch.cuda.CUDAGraph()
                buf.copy_(order[k])
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    graph_loss=update(buf)
            if graph is not None:
                buf.copy_(order[k])
                graph.replay()
                loss=graph_loss
            else:
                loss=update(order[k])
            ep_loss.add_(loss)
        value=ep_loss.item()/steps
        assert np.isfinite(value)
        if ep>=cfg.epochs-cfg.nlast:
            states.append({k:v.cpu() for k,v in model.state_dict().items()})
        print(f'Epoch {ep+1}: objective {value:.5f} after {time.time()-tick:.1f}s',flush=True)
    return states


@torch.inference_mode()
def predict(cfg,states,sample):
    sample.choose(cfg.kernel)
    model=BagNetwork(cfg,sample).cuda().eval()
    # Fixed shapes even for a short final batch. All row-to-row statistics
    # (including BN) are frozen at this point.
    ids=torch.arange(sample.n,device='cuda')
    ids=F.pad(ids,(0,(-sample.n)%cfg.batch))
    predictions=[]
    for state in states:
        model.load_state_dict(state)
        model.eval()
        results=[]
        for idx in ids.split(cfg.batch):
            raw=model(sample,idx)
            logp=-F.softplus(-raw-3.25).sum(-1)
            logits=logp-torch.log((-torch.expm1(logp)).clamp_min(1.e-7))
            results.append(logits.mean(1))
        predictions.append(torch.cat(results)[:sample.n])
    return torch.stack(predictions).mean(dim=0).cpu().numpy()
