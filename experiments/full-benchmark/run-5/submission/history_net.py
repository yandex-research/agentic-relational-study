"""A nonlinear history encoder over the most recent purchase or review tokens."""
from common import *
import dense
import torch
from torch import nn
import torch.nn.functional as F
import gc


def books(D,path):
    c=pl.col;A='product_id';U='customer_id';T='day'
    cat=c('category').list.get(1,null_on_oob=True).str.replace_all('&amp;','&').fill_null('')
    book=D.scan('product').select([A,cat.rank('dense').alias('category'),c('price').cast(pl.Float32),pl.len().over('brand').alias('brandfreq'),c('title').str.len_chars().alias('titlelen'), c('brand').str.starts_with('Visit Amazon').cast(pl.Int8).alias('page')]).collect()
    r=pl.read_parquet(path/'reviews.parquet')
    # same-day exposure and cumulative popularity; chronology runs from large
    # to small values of day. None of these requires later book interactions.
    days=r.group_by(T).agg(pl.len().alias('dayn'),c('verified').mean().alias('dayv'),c('stars').mean().alias('daystar')).sort(T,descending=True)
    days=days.with_columns((c('dayn')/c('dayn').rolling_mean(60,min_samples=1)).alias('burst'),(c('dayv')-c('dayv').rolling_mean(60,min_samples=1)).alias('daydv'),(c('daystar')-c('daystar').rolling_mean(60,min_samples=1)).alias('dayds'))
    daily=r.group_by(A,T).agg(pl.len().alias('titlecount')).sort(A,T,descending=[False,True]).with_columns(c('titlecount').cum_sum().over(A).alias('tot'), (c(T).max().over(A)-c(T)).alias('age'))
    r=r.join(daily,on=[A,T]).join(days.select(T,'burst','daydv','dayds'),on=T).join(book,on=A).sort(U,T,A)
    sel=r.select(((c('rating')-4)*.85).alias('sentiment'),'verified','stars','arc','series','gift','kindle','purchase','brief','page',
                  c('loglen')/2.5, (c('slen')+1).log()/2.,(c('excl')+1).log(),(c('nl')+1).log(),(c('titlelen')+1).log()/2.,
                  (c('price')+1).log(), (c('age')+1).log()/3.,(c('brandfreq')+1).log()/2., (c('tot')+1).log()/3.,(c('titlecount')+1).log()/2.,
                  c('burst').clip(0,3)-1, c('daydv')*5, c('dayds')*5, (c('price')/16).clip(0,4).alias('cost'),
                  (c('tot')/(c('age')+1)).log1p().alias('speed'))
    return tensorize(r,sel)

def fashion(D):
    c=pl.col;A='article_id';U='customer_id';T='day'
    d=D.scan('transactions','t_dat').select([A,U,(D.cut-c('t_dat')).dt.total_days().cast(pl.Int16).alias(T),
           (c('price')*59000).round(0).cast(pl.Float32).alias('price'), (c('sales_channel_id')-1).cast(pl.Int8).alias('online')]).drop_nulls().collect()
    book=D.scan('article').select(A,c('department_no').rank('dense').alias('category'),pl.len().over('product_code').alias('variants'),c('detail_desc').str.len_chars().alias('desclen'),(c('colour_group_code')==9).alias('black'),(c('product_code')/1e6).cast(pl.Float32).alias('code'),c('index_group_no')).collect()
    daily=d.group_by(A,T).agg(pl.len().alias('titlecount'),c('online').mean().cast(pl.Float32).alias('itemweb'),c('price').max().alias('high'),c('price').mean().alias('unit')).sort(A,T,descending=[False,True]).with_columns(c('titlecount').cum_sum().over(A).alias('tot'), (c(T).max().over(A)-c(T)).alias('age'),c('high').cum_max().over(A).alias('full'))
    r=d.join(daily,on=[A,T]).join(book,on=A).sort(U,T,A)
    sel=r.select('online','itemweb','black','code',
                  *[(c('index_group_no')==i).alias('ix'+str(i)) for i in [1,2,3,4,26]],(c('desclen')+1).log()/2.,
                  (c('price')+1).log()-7., (c('age')+1).log()/2.,(c('variants')+1).log()/2., (c('tot')+1).log()/3.,(c('titlecount')+1).log()/2.,
                  (c('unit')/c('full')).alias('unitdisc'),(c('price')/c('full')).alias('discount'), (c('price')%100!=99).alias('offer'),
                  (c('price')/1800).clip(0,4).alias('cost'),(c('tot')/(c('age')+1)).log1p().alias('speed'))
    return tensorize(r,sel)


def tensorize(r,features):
    # day decreases with time. All dates in either database span < 5000 days.
    uid=r['customer_id'].to_numpy().astype('int64')
    day=r['day'].to_numpy()
    key=uid*5000+day
    assert np.all(np.diff(key)>=0)
    log('event sequence',r.shape,features.shape)
    long=lambda a:torch.tensor(a,device='cuda',dtype=torch.long)
    return key, (dense.tensor(features.cast(pl.Float32).to_numpy()).nan_to_num(),
                 long(day),long(uid),long(r['category'].to_numpy()))


def positions(key,u,offset):
    u=np.asarray(u,dtype='int64')
    ix=np.searchsorted(key,u*5000+offset)
    assert np.all(key[ix]//5000==u)
    return np.column_stack([ix,offset])


class Sequence(nn.Module):
    def __init__(self,n,outputs,k):
        super().__init__()
        self.embedding=nn.Embedding(2048,12)
        self.tower=nn.Sequential(
            nn.Linear(n,320,bias=False),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.19),
            nn.Linear(320,192,bias=False),nn.BatchNorm1d(192),nn.SiLU(),nn.Dropout(.16))
        self.first=nn.Sequential(nn.Linear(k+12+9,96),nn.SiLU(),nn.Linear(96,80),nn.SiLU())
        self.next=nn.Sequential(nn.Conv1d(80,80,3,padding=1),nn.SiLU(),nn.Dropout1d(.09),
                                nn.Conv1d(80,80,3,padding=1),nn.SiLU())
        self.weight=nn.Linear(80,1)
        self.head=nn.Sequential(
            nn.Linear(192+5*80,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),nn.Dropout(.24),
            nn.Linear(256,128,bias=False),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(.18),nn.Linear(128,outputs))

    def forward(self,x,ix,base):
        raw,days,users,cats=base
        # First 32 events in each row's observable (reverse time) history
        pos=ix[:,0,None]+torch.arange(32,device='cuda')[None,:]
        j=pos.clip(max=len(days)-1)
        ids=users[j]
        valid=(ids==ids[:,:1]) & (pos<len(days))
        lag=(days[j]-ix[:,1,None]).float()
        lag=torch.where(valid,lag,3500.)
        gap=F.pad(lag[:,1:]-lag[:,:-1],(0,1),value=3500.)
        dom=torch.stack([lag.log1p()/4,(lag<91).float(),(-lag/28).exp(),(-lag/180).exp(),
                         (-lag/400).exp(),(lag<=7).float(),gap.log1p()/4,(gap==0).float(),(gap<7).float()],-1)
        seq=torch.cat([raw[j],dom,self.embedding(cats[j])],dim=-1)
        vm=valid[:,:,None].float()
        emb=self.first(seq)*vm
        out=(self.next(emb.transpose(1,2)).transpose(1,2)+emb)*vm
        att=(self.weight(out).squeeze(-1).masked_fill(~valid,-1000.)-lag/130).softmax(1)
        recent=out[:,0,:]
        avg=out.sum(1)/(vm.sum(1)+.01)
        mx=out.amax(1)
        pooled=(out*att[:,:,None]).sum(1)
        total=(out*(-lag/180).exp()[:,:,None]).sum(1)/4
        return self.head(torch.cat([self.tower(x),recent,avg,mx,pooled,total],dim=1))


def fit(x,y,z,w,tx,tz,base,epochs=7,n=2,callback=None):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    X,Z=dense.transform(x,z)
    Y=dense.tensor(y)
    W=dense.tensor(w[:,None]); W=W/W.mean()
    tx=torch.tensor(tx,dtype=torch.long,device='cuda')
    tz=torch.tensor(tz,dtype=torch.long,device='cuda')
    freq=(Y*W).mean(0).clip(.0005,.9995)
    cw=(.03+freq*(1-freq)).pow(-.33)
    cw[0]*=14
    preds=[]; bs=4096
    for seed in range(n):
        torch.manual_seed(SEED+176+seed)
        net=Sequence(X.shape[1],Y.shape[1],base[0].shape[1]).to('cuda')
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025,fused=True)
        num=len(X)//bs
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,.003,total_steps=num*epochs,pct_start=.1)
        for epoch in range(epochs):
            net.train()
            for idx in torch.randperm(len(X),device='cuda')[:bs*num].view(num,bs):
                opt.zero_grad(set_to_none=True)
                pred=net(X[idx],tx[idx],base)
                loss=(F.binary_cross_entropy_with_logits(pred,Y[idx],reduction='none')*W[idx]*cw).mean()
                loss.backward()
                opt.step()
                sched.step()
            if callback or epoch==epochs-1:
                net.eval()
                with torch.no_grad():
                    out=torch.cat([net(Z[i:i+bs],tz[i:i+bs],base).sigmoid()
                                   for i in range(0,len(Z),bs)]).cpu().numpy()
                if callback:callback(out,f'{seed}-{epoch}')
        log('finished sequence',seed)
        preds.append(out)
        del net,opt,sched
    gc.collect();torch.cuda.empty_cache()
    return np.mean(preds,axis=0)
