"""Multiscale two-channel item sales forecaster."""
from common import *
import torch
from torch import nn
import torch.nn.functional as F

DEVICE='cuda'

def tt(m,kind=torch.float32):return torch.as_tensor(np.asarray(m),device=DEVICE,dtype=kind)

def make_input(D):
    # day 0 is the last observed day, larger indices are older.
    a=pl.col('article_id');day=pl.col('day');p=pl.col('price');online=pl.col('online')
    d=D.scan('transactions','t_dat').select([a,(D.cut-pl.col('t_dat')).dt.total_days().alias('day'),
        (p*59000).round(0).cast(pl.Float32).alias('price'),(pl.col('sales_channel_id')==2).cast(pl.Int8).alias('online')]).drop_nulls().collect()
    v=d.group_by('article_id','day').agg([online.sum().alias('on'),(1-online).sum().alias('off'),(online*p).sum().alias('onrev'),((1-online)*p).sum().alias('offrev'),p.max().alias('high'),((p%100)!=99).mean().alias('offer')])
    articles=D.scan('article').sort('article_id').select('article_id','index_group_no','product_type_no','product_code','colour_group_code','department_no').collect()
    days=v['day'].max()+1
    data=torch.zeros((len(articles),days,6),device=DEVICE)
    data[tt(v['article_id'],torch.long),tt(v['day'],torch.long)]=tt(v.select('on','off','onrev','offrev','high','offer').cast(pl.Float32).to_numpy())
    stamp=torch.arange(days,device=DEVICE)
    first=torch.where(data[:,:,4]>0,stamp[None],-1).amax(1)
    last=torch.where(data[:,:,4]>0,stamp[None],1000).flip([1]).cummin(1)[0].flip([1])
    # article metadata common to all forecasting dates
    eq=articles.select([(pl.col('index_group_no')==i).alias(str(i)) for i in [1,2,3,4,26]]+[(pl.col('colour_group_code')==i).alias('c'+str(i)) for i in [9,10]]+[
         pl.len().over('product_code').log().alias('colors'),a.rank().over('product_code').log().alias('rank')])
    attrs=tt(eq.cast(pl.Float32).to_numpy())
    total=data[:,:,:2].sum(0).clamp(min=1)
    # local scale for each channel using only historical traffic
    run=total.flip(0).cumsum(0).flip(0)
    typical=((run[:-21]-run[21:])/21.).clamp(min=1000)
    amounts=(total[:-21]/typical).clip(.53,2.1)
    traffic=torch.cat([amounts,torch.ones((21,2),device=DEVICE)])
    log('temporal input',data.shape)
    return data,first,last,attrs,traffic

class MarketNet(nn.Module):
    def __init__(self,k,stat,drop):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(k,48,3,padding=1,bias=False),nn.BatchNorm1d(48),nn.SiLU(),
                                nn.Conv1d(48,48,4,padding=2,bias=False),nn.BatchNorm1d(48),nn.SiLU(),nn.Dropout1d(drop),
                                nn.Conv1d(48,48,3,padding=2,dilation=2,bias=False),nn.BatchNorm1d(48),nn.SiLU())
        self.tail=nn.Sequential(nn.Linear(48*6+stat,192,bias=False),nn.BatchNorm1d(192),nn.SiLU(),nn.Dropout(drop),
                                nn.Linear(192,96,bias=False),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(drop/2),nn.Linear(96,5))
    def forward(self,days,attrs):
        r=self.conv(days.transpose(1,2))
        return self.tail(torch.cat([attrs,r[:,:,0],r[:,:,1:4].mean(2),r[:,:,4:7].mean(2),r[:,:,7:14].mean(2),r[:,:,14:28].mean(2),r[:,:,28:].mean(2)],1))

def get(inp,idx,t,train,adjust):
    data,first,last,attrs,traffic=inp
    offset=torch.arange(42,device=DEVICE)[None,:]
    h=t[:,None]+offset
    d=data[idx[:,None],h]
    on,off,ron,roff,price,offer=d.unbind(2)
    rev=ron+roff;cnt=on+off
    u=((rev[:,:14].sum(1)+.3*rev.sum(1)+100)/(cnt[:,:14].sum(1)+.3*cnt.sum(1)+.08)).clip(20,25000)
    def prior(f):return f[:,:3].sum(1)*.84+f[:,:7].sum(1)*.49+f[:,:14].sum(1)*.075
    n=prior(cnt)
    base=prior(rev)
    s=(base+.72*u).clamp(min=1)
    price_mean=rev/cnt.clamp(min=1)
    chadj=traffic[h]
    adj_on=on/chadj[:,:,0];adj_off=off/chadj[:,:,1]
    def rel(f):return torch.log1p(f*7/(n[:,None]+1))
    age=first[idx]-t
    wd=((h%7)*.8976)
    hist=torch.stack([torch.log1p(on),torch.log1p(off),torch.log1p(adj_on),torch.log1p(adj_off),
           torch.log1p(ron/1500),torch.log1p(roff/1500),rel(on),rel(off),rel(adj_on),rel(adj_off),
           torch.log1p(cnt),price_mean/u[:,None],price/u[:,None],offer,
           (age[:,None]==offset).float(), (age[:,None]<offset).float(), torch.sin(wd),torch.cos(wd)],2)
    statics=[torch.log1p(age.clamp(min=0)),(last[idx,t]-t).float(),u.log(),torch.log1p(n),
             torch.log1p(prior(on)),torch.log1p(prior(off)),price.amax(1)/u,
             torch.log1p(rev[:,:7].sum(1)/u),torch.log1p(rev[:,:14].sum(1)/u)]
    for c in [on,off,cnt]:
        statics+= [(c[:,:7]>0).sum(1).float(),(c>0).sum(1).float(),c[:,:3].sum(1)/(n+1),c[:,:7].sum(1)/(c[:,:14].sum(1)+1),
                   torch.log1p(c.sum(1)),torch.log1p(c[:,:7].amax(1))]
    stat=torch.cat([attrs[idx],torch.stack(statics,1)],1)
    if not train:return hist,stat,s,u
    labeld=t[:,None]-1-offset[:,:7]
    # Additional supervision from the observed future channel mix in training
    labels=data[idx[:,None],labeld,:4].sum(1)
    if adjust:
        # partial normalization for total volume fluctuations (training targets only)
        total=inp_total
        change=(total[labeld].sum(1)/total[h[:,:7]].sum(1)).clamp(.65,1.55)
        labels=labels/(change**adjust).repeat(1,2)
    sales=labels[:,2:].sum(1)
    y=torch.stack([torch.log((sales+.72*u)/s),
          torch.log((labels[:,0]+.7)/(prior(on)+.7)),torch.log((labels[:,1]+.7)/(prior(off)+.7)),
          torch.log1p(sales/u),torch.log1p(labels[:,:2].sum(1))],1)
    weight=((1.+s/4000)**.57).clip(max=18.)
    return hist,stat,y,weight

def fit(D,n_models=3,callback=None):
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=True
    inp=make_input(D)
    global inp_total
    inp_total=inp[0][:,:,:2].sum(0).clamp(min=100.)
    days=inp[0].shape[1]
    active=(inp[2]-torch.arange(days,device=DEVICE)[None,:])<23
    # Include shifted training snapshots to cover abrupt releases and stockouts.
    ids=torch.nonzero(active[:,7:days-42]);ids[:,1]+=7
    test=torch.where(active[:,0])[0]
    log('samples',len(ids),len(test))
    bs=4096
    out=[]
    for seed in range(n_models):
        torch.manual_seed(SEED+seed)
        adj=[.0,.62,.34][seed%3]
        k,stat,*_=get(inp,test[:3],torch.zeros(3,device=DEVICE,dtype=torch.long),False,0)
        model=MarketNet(k.shape[2],stat.shape[1],.13).to(DEVICE)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025,fused=True)
        epochs=8;batches=800
        schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.003,total_steps=epochs*batches,pct_start=.1)
        def predict():
            model.eval()
            pred=torch.zeros(len(inp[0]),device=DEVICE)
            with torch.no_grad():
                for select in test.split(bs):
                    feats,att,s,u=get(inp,select,torch.zeros_like(select),False,0)
                    out=model(feats,att)
                    pred[select]=((torch.exp(out[:,0].clamp(max=4))*s-u*.72).clamp(min=0))
            return pred.cpu().numpy()/59000
        for epoch in range(epochs):
            model.train()
            for i in torch.randperm(len(ids),device=DEVICE)[:batches*bs].view(batches,bs):
                batch=ids[i]
                seq,att,y,w=get(inp,batch[:,0],batch[:,1],True,adj)
                optimizer.zero_grad(set_to_none=True)
                pred=model(seq,att)
                err=F.smooth_l1_loss(pred,y,beta=.075,reduction='none')
                loss=((err[:,0]+.15*err[:,1:].sum(1))*w).mean()
                loss.backward();optimizer.step();schedule.step()
            if callback is not None:callback(predict(),f'cnn {seed} epoch{epoch}')
        out.append(predict())
        log('finished net',seed)
    return np.mean(out,axis=0)
