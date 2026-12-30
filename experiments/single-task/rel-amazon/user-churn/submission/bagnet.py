"""Ensemble of tabular nets with channel-wise rank-one weight modulation."""
import torch
from torch import nn
import torch.nn.functional as F
from kernel import Gated, NeighborhoodEncoder


class Shared(nn.Module):
    def __init__(self,k,inp,out,first,drop,norm):
        super().__init__()
        self.linear = nn.Linear(inp,out,bias=False)
        self.left = nn.Parameter(torch.ones(k,inp))
        self.right = nn.Parameter(torch.ones(k,out))
        self.bias = nn.Parameter(torch.zeros(k,out))
        with torch.no_grad():
            if first:
                self.left.copy_(torch.sign(torch.randn_like(self.left)))
            else:
                self.left.normal_(1.,.04)
            self.right.normal_(1.,.04)
            self.bias.uniform_(-.06,.06)
        self.drop = drop
        self.norm = nn.BatchNorm1d(out) if norm=='bn' else None

    def forward(self,x):
        z = self.linear(x*self.left)
        if self.norm is not None:
            z = self.norm(z.flatten(0,1)).view_as(z)
        z = F.silu(z*self.right+self.bias)
        return F.dropout(z,self.drop,self.training)


class BagNetwork(nn.Module):
    def __init__(self,cfg,data):
        super().__init__()
        self.cfg = cfg
        self.kernel = NeighborhoodEncoder(cfg.kernel)
        self.gate = Gated(self.kernel.width,data.names)
        d = data.x.size(-1) + self.kernel.width + self.gate.width
        self.bins = cfg.bins
        if cfg.bins>0:
            # Numeric splines of important time and graph variables, expressed
            # in terms of the rank-Gaussianized inputs.
            heads = '''recency nrev nday days365 days730 month_nu exp_days180
                exp_days91 exp_days365 exp_days21 exp_days45 exp_days7 batchrate
                relative_recency since3 gap365 book_nu user_code ch_minper0 ch_dist0
                ch_scale0 ch_town256 ch_active64 ch_active3064 ch_active30256
                ch_cdiff4 ch_hist64 ch_short256 closest closest_pop maxdist_m
                maxdist_sd maxuser_min reluser_min rauser_min pc_id_m pc_active_m
                pc_ret_m fic_m au_ret_m au_active_m bookcode_min log_words_m log_words_q
                shortrev_m star_m verified_m global_vol_min'''.split()
            self.register_buffer('idx',torch.tensor([data.names.index(k) for k in heads if k in data.names]))
            self.register_buffer('knots',torch.linspace(-2,2,cfg.bins))
            d += len(self.idx)*cfg.bins
        nout = 16  # two types x eight intervals
        if cfg.bags:
            self.stack = nn.Sequential(*[
                Shared(cfg.bags,d if not layer else cfg.width,cfg.width,layer==0,cfg.drop,cfg.norm)
                for layer in range(cfg.depth)])
            self.weight = nn.Parameter(torch.randn(cfg.bags,cfg.width,nout)*(0.55/cfg.width**.5))
            self.bias = nn.Parameter(torch.zeros(cfg.bags,nout))
        else:
            layers = []
            for i in range(cfg.depth):
                layers.extend([nn.Linear(d,cfg.width,bias=False),nn.BatchNorm1d(cfg.width),
                               nn.SiLU(),nn.Dropout(cfg.drop)])
                d = cfg.width
            layers.append(nn.Linear(d,nout))
            self.stack = nn.Sequential(*layers)

    def forward(self,data,index):
        x = self.gate(data.x[index],self.kernel(data.wave[index]))
        if self.bins:
            f = x[:,self.idx]
            v = ((f.unsqueeze(-1)-self.knots)*(self.bins/4)).clamp(-1,1)
            x = torch.cat([x,v.flatten(1)],dim=-1)
        if not self.cfg.bags:
            return self.stack(x)[:,None,:]
        h = self.stack(x[:,None,:])
        return torch.bmm(h.transpose(0,1),self.weight).transpose(0,1)+self.bias
