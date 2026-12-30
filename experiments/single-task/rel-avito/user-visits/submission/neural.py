"""Multi-resolution tabular and session-level predictors."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from events import DAY
from panel import warm_targets


@dataclass(frozen=True)
class Recipe:
    columns: str = 'medium'
    calendar: bool = False
    sequence: str = ''
    n_session: int = 32
    lag: float = .8
    simulation: float = 1.
    recent: float = 1.
    aux: float = .20
    short: float = .8
    start: int = 2
    lr: float = .003
    epochs: int = 7
    burn: int = 1
    seeds: int = 5
    width: int = 256
    dropout: float = .4
    input_drop: float = .2


def choose_columns(frame, recipe):
    drop = '''ua osid family device s_best c_last par_last reg_last loc_last
              cat_mode par_mode loc_mode reg_mode'''.split()
    keys=[]
    # The static and behavioral base block ends at the first peer statistic.
    for key in frame.columns:
        if key=='family_pace':break
        if key in drop:continue
        if recipe.columns=='medium' and key.startswith(('w1_','w2_','old_','recent_','h_','b_')):continue
        keys.append(key)
    if recipe.columns=='small':
        keys='''v s p a d sd pd rv rs rp fv span fracdays rate sessions seqmean avgs a_eff a_share
                d_log d_fone d_smooth m_log m_fone m_sloginv h_count m_all fshort gap20 gap60 aftersearch
                fast short time time_d w4_d w4_v w4_s w4_a w4_fast w7_d w7_v w7_a w_v w_s hre hrshare
                off w1_d w1_v w1_s'''.split()+[k for k in keys if k.startswith(('freq','family','osid'))]
    if recipe.calendar:
        for c in frame.columns:
            if c.startswith(('agent_','ct_','parent_')) and c.endswith(('pace','depth','prior','sfrac')):
                keys.append(c)
            if c.startswith(('cal_wfreq','cal_hfreq','cal_match','cal_adj','cal_relative','cal_align_',
                             'cal_norm_','cal_rate_','cal_week_','cal_novel_','cal_fzero','cal_one_old',
                             'cal_exp_','cal_int_','cal_main_','cal_visit_only','cal_search_only','cal_age_day')):
                keys.append(c)
    return keys


def tensor(arr):
    return torch.as_tensor(np.ascontiguousarray(arr),device='cuda')


def log_transform(x):
    return x.sign()*x.abs().log1p()


def tabular(train, score, cols):
    # Normalization is learned only on training examples.
    x=log_transform(tensor(train[cols].values))
    ref=x.mean(0)
    scale=x.std(0).clamp(min=1e-8)
    x=((x-ref)/scale).clip(-4,4)
    s=log_transform(tensor(score[cols].values))
    return x,((s-ref)/scale).clip(-4,4)


class Sessions:
    """Gather the last n pre-snapshot sessions with padding on the left."""
    def __init__(self, data, freeze):
        arr,keys,uid=data
        mat=tensor(arr)
        idx=[i for i,c in enumerate(keys) if c not in ['cat','cat_parent','start','end']]
        x=log_transform(mat[:,idx])
        self.time=arr[:,1].astype(np.int32)
        # Fit to past sessions up through the last training anchor.
        fit=x[self.time<=(freeze-1)*DAY]
        x=((x-fit.mean(0))/fit.std(0).clamp(min=.15)).clip(-4,4)
        cat=(mat[:,[keys.index('cat')]]==tensor([43,34,66,54,42,47,50,38,22,41,65,48,14,60])).float()
        parent=(mat[:,[keys.index('cat_parent')]]==torch.arange(1,13,device='cuda')).float()
        self.features=torch.cat([x,cat*1.5,parent*1.5],1)
        self.uid=uid
        self.sortkeys=uid*32+((self.time-1).clip(0)//DAY)

    def gather(self, user, date, n):
        stop=np.searchsorted(self.sortkeys,user*32+date)
        start=np.searchsorted(self.uid,user)
        idx=stop[:,None]-np.arange(n,0,-1)[None,:]
        pad=idx<start[:,None]
        idx[pad]=0
        age=(date*DAY)[:,None]-self.time[idx]
        age[pad]=0
        age=tensor(age.astype('f'))
        x=self.features[tensor(idx)]
        extra=torch.stack([(age.log1p()-11.)/3.,(1.+age/DAY).log(),(age<DAY).float(),
                           (age<DAY*4).float(),(age<900).float(),
                           (age/DAY).floor().remainder(7).lt(4).float()],-1)
        ok=tensor(~pad).unsqueeze(-1).float()
        return torch.cat([x,extra,ok],-1)*ok


class Model(nn.Module):
    def __init__(self, n_tab, n_session, n_output, r):
        super().__init__()
        self.style=r.sequence
        self.profile=nn.Sequential(nn.Dropout(r.input_drop),nn.Linear(n_tab,r.width),
                                   nn.BatchNorm1d(r.width,momentum=.08),nn.SiLU(),nn.Dropout(r.dropout))
        n=r.width
        if self.style:
            size=96
            self.token=nn.Sequential(nn.Dropout(r.input_drop),nn.Linear(n_session,size),
                                     nn.SiLU(),nn.Dropout(r.dropout))
            if self.style=='gru':
                self.sequence=nn.GRU(size,size,batch_first=True)
                n+=2*size
            else:
                n+=3*size
        h=96 if self.style else 128
        self.head=nn.Sequential(nn.Linear(n,h),nn.BatchNorm1d(h,momentum=.08),
                                nn.SiLU(),nn.Dropout(r.dropout),nn.Linear(h,n_output))

    def forward(self,x,sessions=None):
        tab=self.profile(x)
        if self.style:
            ok=sessions[:,:,-1:]
            z=self.token(sessions)*ok
            count=ok.sum(1)
            mean=z.sum(1)/(count+1.)
            if self.style=='gru':
                # Forward recurrence over time-ordered user sessions.
                tab=torch.cat([mean,self.sequence(z)[0][:,-1],tab],1)
            else:
                tab=torch.cat([mean,z[:,-1],z.sum(1)/(count.sqrt()+1.),tab],1)
        return self.head(tab)


@torch.no_grad()
def forward(model,x,s):
    model.eval()
    return torch.cat([model(x[j:j+4096],None if s is None else s[j:j+4096])
                      for j in range(0,len(x),4096)])


def train(panel, r, seed):
    """Fit multi-task networks, ensemble over initializations and epochs.

    Return logits for the regular prediction and (if enabled) three different
    degrees of simulated censoring. No test query is involved.
    """
    meta=panel.targets
    use=(meta.cut>=r.start).to_numpy()
    meta=meta.loc[use]
    cols=choose_columns(panel.x,r)
    x,xv=tabular(panel.x.loc[use],panel.score,cols)
    y,w,heads=warm_targets(meta,panel.freeze,r.lag,r.simulation,r.aux,r.recent,r.simulation>0,r.short)
    pi=np.clip((w*y).sum(0)/(w.sum(0)+1e-6),.001,.999)
    intercept=torch.logit(tensor(pi))
    y=tensor(y)
    w=tensor(w)
    w=w/w.mean()
    s=sv=None
    if r.sequence:
        seq=Sessions(panel.tokens,panel.freeze)
        s=seq.gather(meta.id.values,meta.cut.values,r.n_session)
        sv=seq.gather(panel.score.index.to_numpy(),np.full(len(xv),panel.freeze),r.n_session)
    out_keys=['obs']+([0,2,4] if r.simulation>0 else [])
    idx=[heads[(panel.horizon,k)] for k in out_keys]
    logits=[]
    for i in range(r.seeds):
        torch.manual_seed(seed+i)
        model=Model(x.shape[1],0 if s is None else s.shape[2],y.shape[1],r).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=r.lr,weight_decay=.05,fused=True)
        for epoch in range(r.epochs):
            model.train()
            for b in torch.randperm(len(x),device='cuda').split(2048):
                if len(b)<512:continue
                opt.zero_grad(set_to_none=True)
                pred=model(x[b],None if s is None else s[b])+intercept
                loss=F.binary_cross_entropy_with_logits(pred,y[b],weight=w[b])
                loss.backward()
                opt.step()
            if epoch>=r.burn:
                logits.append((forward(model,xv,sv)+intercept)[:,idx].cpu().numpy())
    return dict(zip(out_keys,np.mean(logits,axis=0,dtype=np.float64).T))
