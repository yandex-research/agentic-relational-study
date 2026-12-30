"""A permutation-invariant view model. Predict a milestone hazard both locally
(per thread) and globally (from the complete posting history)."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from activation import convert

CAP = 16
# Apart from the question itself and the user context, let each question
# see the time of the first/last award relative to when it was posted.
TIMING = 18


def question_sets(store, dates):
    z, sets, hist = [],[],[]
    offset=0
    for d in dates:
        q = store.load('q',d)
        x = store.load('x',d)
        q = pd.concat([q,store.qlang.iloc[:len(q)]],axis=1)
        q = q.loc[q.qu<len(x)].reset_index(drop=True)
        u=q.pop('qu').to_numpy()
        q.pop('qid')
        counts = x.a_q.values[u]
        added={}
        tiers=['popular','notable','famous']
        for s in tiers:
            for name in (['last'] if s=='famous' else ['last','first']):
                ago=x[f'b_{s}_question_{name}'].values[u]
                old=q.age.values-ago
                k=s+name
                added[k+'valid']=old>0
                added[k+'gap']=np.where(old>=0,old,9999)
                added[k+'ratio']=np.where(old>=0,(ago+30)/(1+np.maximum(0,old)),0)
            added[s+'count']=x['b_'+s+'_question'].values[u]/counts
        # Bounded-size sets of threads. Keep the highest-exposure ones in
        # very large histories; the global branch always sees the full stats.
        rank=np.lexsort((-q.views.values,u))
        group,x0,n=np.unique(u[rank],return_index=True,return_counts=True)
        assert np.array_equal(group,np.flatnonzero(x.a_q.values>0))
        jx=np.arange(CAP)[None,:]
        points=rank[np.minimum(x0[:,None]+jx,len(u)-1)]
        sets.append(np.where(jx<n[:,None],points+offset,-1))
        offset+=len(u)
        hist.append(np.column_stack([x['b_'+s+'_question'].values[group]/n for s in tiers]).clip(0,1))
        z.append(pd.concat([q,pd.DataFrame(added,dtype=np.float32)],axis=1))
    return pd.concat(z,ignore_index=True),np.vstack(sets),np.vstack(hist)


class Model(nn.Module):
    def __init__(self,n,m,h,drop):
        super().__init__()
        def layer(num):
            return [nn.Linear(num,h),nn.LayerNorm(h),nn.SiLU()]
        self.body=nn.Sequential(*layer(n-TIMING),nn.Dropout(drop),*layer(h))
        self.past=nn.Linear(h,3)
        self.q=nn.Sequential(*layer(h+3+TIMING),nn.Dropout(drop),*layer(h))
        self.g=nn.Sequential(nn.Linear(m,h),nn.BatchNorm1d(h),nn.SiLU(),nn.Dropout(drop))
        self.head=nn.Sequential(nn.Linear(h*3,h),nn.BatchNorm1d(h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,5))
        self.local=nn.Sequential(nn.Linear(h*2,64),nn.SiLU(),nn.Dropout(drop),nn.Linear(64,4))
        with torch.no_grad():
            self.head[-1].bias[:]=-3.
            self.local[-1].bias[:]=-4.

    def forward(self,data,points,x):
        mask=points>=0
        h=data[points]
        m=mask.sum(1,keepdim=True)
        b=self.body(h[:,:,:-TIMING])
        pp=self.past(b)
        past=(pp.sigmoid()*mask[:,:,None]).sum(1)/m
        q=self.q(torch.cat([b,h[:,:,-TIMING:],pp],-1))
        z=self.g(x)
        avg=(q*mask[:,:,None]).sum(1)/m
        mx=q.masked_fill(~mask[:,:,None],-100.).amax(1)
        global_pred=self.head(torch.cat([avg,mx,z],1))
        pred=self.local(torch.cat([q,z[:,None,:].expand_as(q)],-1))
        # 1 - product of the probabilities of no milestone on each thread
        pred=-(F.softplus(pred)*mask[:,:,None]).sum(1)
        return global_pred,-torch.expm1(pred),past


def predict(store,z,w,targets,seed):
    x,points,history=question_sets(store,store.train)
    v,vi,_=question_sets(store,[store.cutoff])
    x,v=convert(x,v)
    def gpu(a):return torch.as_tensor(a,device='cuda')
    Y=gpu(targets.astype('float32'))
    A=gpu(history.astype('float32'))
    I,J=gpu(points),gpu(vi)
    weight=gpu([3.,1.,1.,1.,.4])
    preds=[]
    for i in range(3):
        torch.manual_seed(seed+i+401)
        net=Model(x.size(1),z.size(1),[96,128,64][i],[.18,.24,.25][i]).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03,fused=True)
        for epoch in range(16):
            net.train()
            opt.param_groups[0]['lr']=.002*(.45+.55*np.cos(1.47*epoch/16))
            for ii in torch.randperm(len(Y),device='cuda').split(4096):
                if len(ii)<2:continue
                g,l,a=net(x,I[ii],z[ii])
                u=Y[ii]
                loss = F.binary_cross_entropy_with_logits(g,u,weight=weight)
                loss += F.binary_cross_entropy(l.clamp(.000001,.999999),u[:,:4],weight=weight[:4])
                loss += [.4,.15,1][i]*F.binary_cross_entropy(a.clamp(.000001,.999999),A[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch>=8:
                net.eval()
                with torch.no_grad():
                    out=[]
                    for j in torch.arange(len(w),device='cuda').split(16384):
                        g,l,_=net(v,J[j],w[j])
                        out.append(.85*l[:,0]+.15*g[:,0].sigmoid())
                    preds.append(torch.cat(out).cpu().numpy())
    return np.mean(preds,axis=0)
