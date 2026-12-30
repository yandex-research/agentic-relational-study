"""Models that combine review timing, style & value with readership cohorts."""
import time

import numpy as np
import torch
from torch import nn

from learner import MLP


def inputs(names):
    # `representation` appends 20 rate and count variables followed by
    # additional customer and cohort covariates.
    behavioral = [i for i,k in enumerate(names) if not k.startswith(('nn_','grp_','cx_','pat_'))]
    community = [i for i,k in enumerate(names) if k.startswith(('nn_','grp_','cx_','pat_'))
                 or k in ('cust','rec','n_9999','n_91','days_91','idmin','idmean',
                          'age','co_reg','co_days','verified')]
    behavioral.extend(range(len(names),len(names)+20))
    community.extend(range(len(names)+20,len(names)+44))
    return dict(hidx=torch.tensor(behavioral,device='cuda'),
                gidx=torch.tensor(community,device='cuda'))


class Profiles:
    """Neighborhood summaries at 12 spatial scales, on the two sides of the key.
    Store half precision tensors on the GPU; use training-only statistics.
    """
    def __init__(self, arrays, test):
        start=time.time()
        self.arr=torch.empty((sum(len(a) for a in arrays), *arrays[0].shape[1:]),
                             device='cuda',dtype=torch.float16)
        off=0
        for x in arrays:
            self.arr[off:off+len(x)]=torch.tensor(x,device='cuda')
            off+=len(x)
        sd,mu=torch.std_mean(self.arr[::101].float(),dim=0)
        sd.clamp_(min=.012)
        def normalize(a):return a.float().sub_(mu).div_(sd).clip_(-6.,6.)
        for chunk in self.arr.split(150000):chunk.copy_(normalize(chunk))
        self.va=normalize(torch.tensor(test,device='cuda'))
        print('cohort tensors',self.arr.shape,f'{time.time()-start:.1f}s',flush=True)
    def batch(self,i):return self.arr[i].float()
    def evaluate(self,j,k):return self.va[j:k]


def dense(n, m, drop=0.):
    return nn.Sequential(nn.Linear(n,m,bias=False),nn.BatchNorm1d(m),nn.SiLU(),nn.Dropout(drop))


def conv(n,m,drop):
    return nn.Sequential(nn.Conv1d(n,m,3,padding=1,bias=False),nn.BatchNorm1d(m),
                         nn.SiLU(),nn.Dropout(drop))


class Fusion(nn.Module):
    """Separate behavioral & graph branches, and a skip path with all features."""
    def __init__(self, n, out, drop, units, activation, hidx, gidx,
                 profile='conv', channels=32):
        super().__init__()
        self.hidx=hidx
        self.gidx=gidx
        self.profile=profile
        self.channels=channels
        def block(k,h):
            return nn.Sequential(dense(k,h,drop*.75),dense(h,h//2))
        if profile=='flat':
            self.band=nn.Sequential(nn.Linear(channels*2,48),nn.SiLU(),nn.Dropout(.15),
                                    nn.Linear(48,16),nn.SiLU(),nn.Flatten(),nn.BatchNorm1d(192))
        if profile=='conv':
            self.band=nn.Sequential(conv(channels*2,64,.15),nn.Conv1d(64,16,3,padding=1,bias=False),
                                    nn.SiLU(),nn.Flatten(),nn.BatchNorm1d(192))
        gwidth=256 if profile else 192
        self.graph=block(len(gidx)+(192 if profile else 0),gwidth)
        self.time=block(len(hidx),256)
        self.skip=dense(n,128)
        self.mlp=MLP(gwidth//2+256,out,drop,units[1:],activation)

    def forward(self,x,more=None):
        beh=self.time(x.index_select(1,self.hidx))
        graph=x.index_select(1,self.gidx)
        if self.profile:
            z=more[:,:,:self.channels].reshape(len(x),12,2*self.channels)
            if self.profile=='conv':z=z.transpose(1,2)
            graph=torch.cat([graph,self.band(z)],1)
        return self.mlp(torch.cat([beh,self.graph(graph),self.skip(x)],1))


class MultiView(nn.Module):
    def __init__(self,n,out,drop,units,activation,hidx,gidx,channels=32,**kwargs):
        super().__init__()
        self.hidx=hidx
        self.gidx=gidx
        self.channels=channels
        self.time=nn.Sequential(dense(len(hidx),192,drop*.65),dense(192,96))
        self.graph=nn.Sequential(dense(len(gidx),192,drop*.65),dense(192,96))
        self.conv=nn.Sequential(conv(2*channels,64,drop*.4),conv(64,32,drop*.4),
                                nn.Flatten(),dense(32*12,96))
        self.skip=dense(n,128,drop*.5)
        self.mlp=nn.Sequential(dense(416,256,drop),dense(256,128,drop*.8),nn.Linear(128,out))

    def forward(self,x,more=None):
        beh=self.time(x.index_select(1,self.hidx))
        g=self.graph(x.index_select(1,self.gidx))
        b=more[:,:,:self.channels].reshape(len(x),12,2*self.channels).transpose(1,2)
        return self.mlp(torch.cat([beh,g,self.conv(b),self.skip(x)],1))


class Split(nn.Module):
    """Version without a joint skip: reduce the profiles and customer graph
    first, then combine with the behavioral branch."""
    def __init__(self,n,out,drop,units,activation,hidx,gidx,channels=32,**kwargs):
        super().__init__()
        self.hidx=hidx
        self.gidx=gidx
        self.channels=channels
        self.time=nn.Sequential(dense(len(hidx),256,drop),dense(256,160))
        self.graph=nn.Sequential(dense(len(gidx),192,drop*.7),dense(192,96))
        self.conv=nn.Sequential(conv(2*channels,64,drop*.35),conv(64,24,drop*.4),
                                nn.Flatten(),dense(24*12,96))
        self.proj=nn.Sequential(dense(96*2,128,drop*.8),dense(128,64))
        self.mlp=nn.Sequential(dense(160+96+64,224,drop*.9),dense(224,128,drop*.8),nn.Linear(128,out))

    def forward(self,x,more=None):
        beh=self.time(x.index_select(1,self.hidx))
        g=self.graph(x.index_select(1,self.gidx))
        b=more[:,:,:self.channels].reshape(len(x),12,2*self.channels).transpose(1,2)
        q=self.proj(torch.cat([self.conv(b),g],1))
        return self.mlp(torch.cat([beh,g,q],1))


class Context(nn.Module):
    """Condition convolutions over neighborhood scales on the user's graph features."""
    def __init__(self,n,out,drop,units,activation,hidx,gidx,channels=32,**kwargs):
        super().__init__()
        self.hidx=hidx
        self.gidx=gidx
        self.channels=channels
        self.time=nn.Sequential(dense(len(hidx),256,drop*.8),dense(256,128))
        self.graph=nn.Sequential(dense(len(gidx),192,drop*.6),dense(192,96))
        self.ctx=nn.Linear(96,16)
        self.conv0=conv(channels*2,64,drop*.4)
        self.conv1=conv(64+16,64,drop*.5)
        self.conv2=conv(64,32,drop*.4)
        self.pool=dense(32*12,96)
        self.skip=dense(n,128,drop*.5)
        self.proj=dense(96*2,128)
        self.mlp=nn.Sequential(dense(3*128,256,drop),dense(256,128,drop*.8),nn.Linear(128,out))

    def forward(self,x,more=None):
        sh=self.time(x.index_select(1,self.hidx))
        sg=self.graph(x.index_select(1,self.gidx))
        b=more[:,:,:self.channels].reshape(len(x),12,2*self.channels).transpose(1,2)
        a=self.conv0(b)
        c=self.ctx(sg).unsqueeze(2).expand(-1,-1,12)
        z=self.conv1(torch.cat([a,c],1))
        z=self.pool(self.conv2(z+a).flatten(1))
        q=self.proj(torch.cat((sg,z),1))
        return self.mlp(torch.cat([sh,q,self.skip(x)],1))
