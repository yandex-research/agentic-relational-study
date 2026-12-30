"""Symmetric multiscale encoders for the historical reviewer graph."""
import torch
from torch import nn
import torch.nn.functional as F


class NeighborhoodEncoder(nn.Module):
    """Two sets of historical aggregates around a customer, at geometric radii.

    Use a shared MLP for all radii. Then aggregate the two sides with shared
    weights, a mean and an absolute difference. In particular there isn't a
    directional sequence of users or an ordering of queries in this model.
    """
    width = 80

    def __init__(self, kind):
        super().__init__()
        self.timeline = kind == 'timeline'
        if self.timeline:
            # Static counts and histograms of age, recency, etc. in 9 bins.
            self.nr, self.nc = 14, 67
            on_each_side = [1] + [2**k for k in range(13)]
            self.smoothing = .002
            nin, hidden = self.nc*3 + 54 + 1, 96
        else:
            self.nr, self.nc = 12, 25
            on_each_side = [2] + [2**k for k in range(1,12)]
            self.smoothing = .01
            nin, hidden = self.nc*4 + 1, 80
        self.register_buffer('scale',torch.tensor(on_each_side,dtype=torch.float).view(1,1,-1,1))
        self.register_buffer('idx',torch.arange(self.nr,dtype=torch.float).view(1,1,-1,1)/(self.nr/2)-1)
        self.innorm = nn.BatchNorm1d(self.nc*self.nr)
        self.pool = nn.Sequential(
            nn.Linear(nin,hidden), nn.SiLU(), nn.Dropout(.15 if self.timeline else .12),
            nn.Linear(hidden,32), nn.SiLU())
        self.local = nn.Sequential(
            nn.Linear(self.nr*32,112,bias=False), nn.BatchNorm1d(112), nn.SiLU(),
            nn.Dropout(.2 if self.timeline else .18))
        self.end = nn.Sequential(
            nn.Linear(224,128,bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(.15),
            nn.Linear(128,self.width,bias=False), nn.BatchNorm1d(self.width))

    def forward(self,v):
        # Variance-stabilized rates, changes across scales, cumulative levels
        # over time or distance, and between-subregion contrasts.
        p = v.float().view(-1,2,self.nr,self.nc)
        amp = (p+self.smoothing).sqrt()
        st = self.innorm(amp.reshape(-1,self.nr*self.nc)).view_as(p)
        delta = F.pad(amp[:,:,:-1]-amp[:,:,1:], (0,0,0,1))*self.scale.sqrt()
        if self.timeline:
            cum = p[:,:,:,13:].reshape(len(v),2,14,6,9).cumsum(-1).flatten(3)
        else:
            cum = (p*self.scale).cumsum(2)/self.scale.cumsum(2)
        level = (cum+.01).sqrt()
        contrast = (amp-amp.mean(1,keepdim=True))*self.scale.sqrt()
        x = torch.cat([st, delta.clamp(-4,4), 2.*level, contrast.clamp(-4,4),
                       self.idx.expand(len(v),2,-1,-1)],dim=-1)
        h = self.pool(x)
        z = self.local(h.reshape(-1,self.nr*32)).view(len(v),2,-1)
        return self.end(torch.cat([z.mean(1),(z[:,1]-z[:,0]).abs()],dim=1))


class Gated(nn.Module):
    """The usefulness of a neighborhood depends on personal history and affinity."""
    def __init__(self,width,names):
        super().__init__()
        keys = ['user_code','bookcode_min','nrev','nday','days365','recency','tenure',
                'exp_days180','fic_m','log_words_q','reluser_min','closest','closest_age',
                'closest_idgap','maxdist_m','maxdist_sd','pc_id_m','batchrate']
        indices = [j for j,name in enumerate(names) if name.startswith(('ch_', 'h_')) or name in keys]
        self.register_buffer('cols',torch.tensor(indices,dtype=torch.long))
        self.q = nn.Sequential(nn.Linear(len(indices),96,bias=False), nn.BatchNorm1d(96),
                               nn.SiLU(), nn.Dropout(.1), nn.Linear(96,width))
        self.width = width

    def forward(self,x,z):
        g = self.q(x[:,self.cols]).tanh()
        return torch.cat([x,z,g*z],dim=1)
