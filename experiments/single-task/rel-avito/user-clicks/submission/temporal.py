"""Multi-task day-level model. Every timestep has labels at several horizons.
The auxiliary same-day head operates on the activity representation *before*
feeding in the click counts. Other heads forecast clicks on later days.
"""
import time
import pandas as pd
import numpy as np
import polars as pl
from polars import col as C
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from events import DAY
from features import cnt, sum_, mean, composition, static_features, user_view, user_search

def daily(frames,t):
    s,v,p=[frames[k].filter(C('d')<t) for k in ('sr','visits','phones')]
    def by(df,prefix,a):
        return df.group_by('u','d').agg([v.alias(prefix+k) for k,v in a.items()])
    g=C('gap');hr=C('t')%DAY//3600
    tm={'':pl.len(), 'ips':cnt('ip'), 'sessions':(g>1800).sum()+1,'hours':(C('t')//3600).n_unique(),
       'hrfirst':hr.first(),'hrlast':hr.last(),'hrspan':(C('t').max()-C('t').min())/60,
       'late':(hr>20).mean(),'time':g.filter(g<1200).sum(),'std':g.filter(g<1200).std(),
       'fast':(g<10).sum(),'pv':g.filter(g<=900).log1p().mean(), 'gapmed':g.filter(g<=900).median(),
       'slow':g.is_between(40,600).mean(), 'fastp':(g<=10).mean(),'new':(g<5).mean()}
    comp=composition()
    del comp['cap'],comp['parlast']
    sc={'n1':sum_('n1'),'n2':sum_('n2'),'imp':sum_('n3'),'y':sum_('y'),'ytop':sum_('ytop'),
        'ynew':sum_('newclick'),'login':mean('login'),'f':sum_('fresh'),'f2':sum_('fresh2'),
        'h':mean('h'),'hmax':C('hmax').max(),'hmed':C('h').median(),'eh':sum_('eh'),
        'h_sum':sum_('hsum'),'eh_avg':mean('eh'),'ad1':cnt('ad1'),'ad7':cnt('ad7'),
        'orgprice':mean('orgprice'),'prmprice':mean('prmprice'),'orgtitle':mean('orgtitle'),
        'full':(C('n')==5).mean(),'eligible':(C('n1')>0).sum(),'match':mean('match'),
        'cats0':(C('cat')==0).mean(),'cat12':(C('cat')==12).mean(),'clevel':mean('cat_level'),
        'query':(C('qlen')>0).mean(),'nq':cnt('q'),'qlen':mean('qlen'),'qchg':sum_('qchange'),
        'opp':sum_('opp'),'eng':sum_('eng'),'oppmax':C('opp').max(),'engmax':C('eng').max(),
        'oppmean':mean('opp'),'engmean':mean('eng'),'nopp':(C('opp')>.015).sum(), 'neng':(C('eng')>.02).sum()}
    vc={'org':(C('rdelay')<=600).sum(),'prom':((C('typ')==2)&(C('rdelay')<=600)).sum(),
        'inmin':(C('delay')<=60).sum(),'near':(C('delay')<=15).sum(),'in10min':(C('delay')<=600).sum(),
        'same':((C('delay')<=600)&(C('sp')==C('parent'))).sum(),
        'ads':cnt('ad'),'rep':(C('anum')>1).mean(),'newads':(C('anum')==1).sum(),
        'orgshort':(C('rdelay')<60).sum(),'title':mean('title_len'),'zero':(C('price')==0).mean()}
    pc={'':pl.len(),'ads':cnt('ad'),'price':mean('price')}
    xs=by(s,'s',{**tm,**comp,**sc});xv=by(v,'v',{**tm,**comp,**vc});xp=by(p,'p',pc)
    x=xs.join(xv,on=['u','d'],how='full',coalesce=True).join(xp,on=['u','d'],how='full',coalesce=True).fill_null(0)
    x=x.with_columns((C('vorg')/(C('s')+1)).alias('op'),(C('v')/(C('s')+1)).alias('vol'),
                      (C('vnear')/(C('s')+1)).alias('near'),(C('p')/(C('v')+1)).alias('pp'),
                      (C('vsame')/(C('s')+1)).alias('rate'),(C('sf')/(C('s')+1)).alias('fresh'),
                      (C('s')>0).alias('sd'),(C('v')>0).alias('vd'),
                      (C('sy')>0).alias('syd'),(C('sy')>1).alias('sym'))
    return x.sort('u','d')


def arrays(frames,end,x,device='cuda'):
    def t(v):return torch.as_tensor(np.asarray(v),device=device,dtype=torch.float32)
    def normal(z):
        z=np.log1p(z.astype('float32'))
        return ((z-z.mean(0,dtype=np.float64))/(1e-5+z.std(0,dtype=np.float64))).clip(-4,4).astype('float32')
    statics=static_features(frames['agents']).sort('u')
    st=statics.drop('u','agent','os','device','family').cast(pl.Float32).fill_null(0).to_numpy()
    st=t(normal(st))
    n=len(st)
    cols=[k for k in x.columns if k not in ['u','d'] and not k.startswith('sy')]
    u=x['u'].to_numpy();d=x['d'].to_numpy();idx=(torch.as_tensor(u.copy(),device=device,dtype=torch.long),torch.as_tensor(d.copy(),device=device,dtype=torch.long))
    def full(a):
        z=torch.zeros(n,end,a.shape[-1],device=device)
        z[idx]=t(a)
        return z
    dx=full(normal(x.select(cols).to_numpy()))
    hist=['sy','syd','sym','sytop','synew','s','v','p','sd','vd','sf','vorg','vprom','vsame','sopp','seng','seh','scats','vcats']
    totals=full(x.select(hist).to_numpy())
    z=totals.cumsum(1)
    one=torch.ones_like(totals[:,:,0])
    age=one.cumsum(1)
    gap=age-torch.cummax(age*totals[:,:,8],1)[0]
    y=z[:,:,0];s=z[:,:,5];v=z[:,:,6];sd=z[:,:,8]; vd=z[:,:,9];ex=z[:,:,14];en=z[:,:,15]
    direct=[gap,age,y/(sd+1),y/age,(y+.5)/(ex+.5),(y+.5)/(en+.5),s/(sd+1),v/(vd+1),
            v/(s+3),ex/(sd+1),en/(sd+1),s/age,v/age,sd/age,vd/age]
    direct=torch.cat([z,torch.stack(direct,dim=-1)],-1).log1p()
    def press(a):
        return (a/a.square().mean((0,1),keepdim=True).sqrt().clamp(min=.0001)).clamp(0,5)
    direct=press(direct); dy=press(totals[:,:,:5].log1p()); active=(totals[:,:,5]+totals[:,:,6]+totals[:,:,7]>0).float()
    # all h-day windows starting on the following day. Some targets are
    # masked out at the end of the sequence, where they aren't yet observed.
    def tasks(h):
        dest=(z[:,h:]-z[:,:-h]) if h else totals
        y=dest[:,:,0];s=dest[:,:,5];eng=dest[:,:,15]
        label=torch.stack([(y>1).float(),(y>0).float(), y.clamp(max=5)/5,
                           1-(-eng).exp(),1-(-s/20).exp()],-1)
        mask=(s>0).float()
        if h:mask=mask*(sd[:,:-h]>0).float()
        base=(label*mask[:,:,None]).sum((0,1))/mask.sum()
        return (label,mask,base.clamp(.001,.99))
    ys=[tasks(h) for h in (4,2,1,0)]
    return (dx,dy,active,direct,st),ys


def history_extra(store,nusers,end,selection='core',device='cuda'):
    # Sparse dynamic feature matrix: keep only users with any prior activity.
    dfs=[]; idx=[]
    for t in range(1,end+1):
        x=store[t]
        if selection=='core':
            x=x[[k for k in x.columns[:x.columns.get_loc('s_newer')+1] if k not in ('agent','os','device','family','scap','sparlast','vcap','vparlast')]]
        elif selection=='lite':
            x=x["""
                s sdays srec sage sspan shours sips swk sduration sfast smedgap s1d s4d scats
                sparlast sauto shome sphone selectronics sy sydays syrec syage sye sytop syf sycats
                simps sh shs sfresh sfresh2 sfreshh sn1 sn2 sfullp squeryp slogin slevel scat12 se
                sew sem v vdays vrec vage vhours vips vwk vwkdaytime vduration vfast vmedgap vslow
                v1d v4d vcats vpars vlocs vchg vcars vauto vhome vfurn vphone velectronics
                vprice_std vads vrep vctxcats vinmin vin10min vsame vsamecat vorganic vorganic2
                vslothi vorganic_short vfast2 p pads pdays dad dtwoy dmanys dnsmax dnvmax dymax
                dehmax sc_ctr vc_ctr y_ps y_pe y_pv y_pa e_pa y_pe4 v_ps v_ps4 p_pv org_ps org_pv
                prom_pn vmin_ps vmin_pv v10m_ps v10m_pv fresh_pi q_ps growth_y growth_e growth_s
                growth_v v_pd v_pa v_pcat v_pcatd s_pd s_pa s_pcat s_pcatd
            """.split()]
        else:
            x=x[[k for k in x.columns if k not in ('agent','os','device','family','scap','sparlast','vcap','vparlast') and not k.startswith(('opp','eng','tex_'))]]
        x=x[(x.s+x.v)>0]
        dfs.append(x);idx.append(x.index.values*end+(t-1))
    M=pd.concat(dfs).to_numpy().astype('float32');m1=np.log1p(np.maximum(M,0));del M,dfs
    m=(m1.mean(axis=0,dtype=np.float64)).astype('float32');std=m1.std(axis=0,dtype=np.float64).astype('float32')
    d=(m1-m)/(std+.0001);d=d.clip(-4,4)
    z=torch.zeros(nusers*end,d.shape[1],device=device)
    z[torch.tensor(np.concatenate(idx),device=device)]=torch.tensor(d,device=device)
    return z.reshape(nusers,end,-1)


def morelabels(arr):
    f,ys=arr
    # Variable length windows near end, with emphasis on activity on the next day
    var=(ys[0][0],ys[1][0][:,-2:],ys[2][0][:,-1:]);m=(ys[0][1],ys[1][1][:,-2:],ys[2][1][:,-1:]);
    y=torch.cat(var,1);m=torch.cat(m,1)*(.15+.85*ys[2][1]);p=(y*m[:,:,None]).sum((0,1))/m.sum()
    return f,ys+[(y,m,p)]

class Hyb(nn.Module):
    def __init__(self,features,num_extra=0,hidden=48,drop=.35,rnn=True,skip=True,static=True,pool=True):
        super().__init__()
        dx,dy,activity,direct,st=features
        self.static=static
        self.skip=skip
        self.pool=pool
        self.encoder=nn.Sequential(nn.Dropout(drop*.50),nn.Linear(dx.size(-1),hidden),nn.SiLU(),nn.Dropout(drop),nn.Linear(hidden,hidden),nn.SiLU())
        self.day=nn.Linear(hidden,5)
        self.rnn=nn.GRU(hidden+dy.shape[-1]+1,hidden,batch_first=True) if rnn else None
        self.agg=nn.Sequential(nn.Dropout(drop*.6),nn.Linear(num_extra,hidden),nn.SiLU(),nn.Dropout(drop)) if num_extra else None
        self.decoder=nn.Sequential(nn.Dropout(drop*.6),nn.Linear(hidden*(2*int(pool)+int(rnn)+int(num_extra>0))+(direct.size(-1) if skip else 0)+(st.size(-1) if static else 0),96),nn.SiLU(),nn.Dropout(drop+.1),nn.Linear(96,20))

    def forward(self,x,y,act,direct,st,ex):
        e=self.encoder(x)*act[:,:,None]
        total=e.cumsum(1)
        pool=total/act.cumsum(1).clamp(min=1)[:,:,None]
        features=[total*.25,pool] if self.pool else []
        if self.rnn is not None:
            h,_=self.rnn(torch.cat([e,y,act.unsqueeze(-1)],-1))
            features.append(h)
        if self.agg is not None:features.append(self.agg(ex))
        if self.skip:features.append(direct)
        if self.static:features.append(st[:,None,:].expand(-1,x.shape[1],-1))
        out=self.decoder(torch.cat(features,-1))
        return out[:,:,:5],out[:,:,5:10],out[:,:,10:15],self.day(e),out[:,:,15:]


def run_hyb(arr,extra,ref_ids,seed=0,batch=1024,epochs=(4,7,10),aux=.14,scales=(1.,.5,.4,.15,.65),lr=.002, **kw):
    torch.manual_seed(seed)
    f,ys=arr
    device=f[0].device
    model=Hyb(f,num_extra=extra.shape[-1] if extra is not None else 0,**kw).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.03,fused=True)
    use=torch.where(f[2].sum(1)>0)[0]
    lossw=torch.tensor([.45,.35,.2,aux,aux*.4],device=device)
    out={}
    for epoch in range(max(epochs)):
        model.train()
        for idx in use[torch.randperm(len(use),device=device)].split(batch):
            pred=model(*[x[idx] for x in f],extra[idx] if extra is not None else None); loss=0
            for j,(label,mask,base) in enumerate(ys):
                if scales[j]<=0:continue
                logits=pred[j][:,:label.shape[1]]+torch.logit(base)
                ce=bce(logits,label[idx],reduction='none')*(lossw/(base+.005))
                submask=mask[idx]
                loss=loss+scales[j]*(ce.sum(-1)*submask).sum()/submask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch+1 in epochs:
            model.eval()
            with torch.no_grad():
                scores=[]
                for i in range(0,f[0].shape[0],8192):
                    pred=model(*[x[i:i+8192] for x in f],extra[i:i+8192] if extra is not None else None)
                    scores.append(torch.stack([a[:,[-1,-3],:3] for a in (*pred[:3],pred[-1])],2))
                values=torch.cat(scores,0).cpu().numpy()
                out[epoch+1]=np.concatenate([values[:,0],values[ref_ids,1]])
    return out


def temporal_ensemble(store, frames, end, ref_ids, seed):
    start=time.time()
    training=morelabels(arrays(frames,end,daily(frames,end)))
    result={}
    for i,selection in enumerate(('days','lite','full','core')):
        extra=None if selection=='days' else history_extra(store,len(frames['agents']),end,selection)
        avg=[]
        for k in range(7):
            args = {}
            if selection=='days':
                args.update(rnn=(k%3!=1),skip=(k%3!=2),drop=.32)
            elif selection=='full':
                args.update(skip=False)
            elif selection=='core':
                args.update(hidden=96,drop=.45,aux=.1,scales=(.65,.3,.2,.3,1.))
            eps=(5,8,10) if selection=='days' else (4,6,8)
            trials=run_hyb(training,extra,ref_ids,seed=seed+200*i+k,epochs=eps,**args)
            for pred in trials.values():
                # Simultaneously predict the 4, 2 and 1-day and variable-window outcomes.
                avg.append(np.average(pred,axis=1,weights=[.34,.18,.13,.35])@np.array([.42,.32,.26]))
        result[selection]=np.mean(avg,axis=0)
        print('sequence',selection,round(time.time()-start,1),'s elapsed',flush=True)
        del extra
    return pd.DataFrame(result)
