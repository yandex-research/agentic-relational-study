"""Forecast question upvote rates with a small tabular + event sequence net."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from forecast import forecast, training_factors
from timeline import VAL, HORIZON


TEXT = '''t_wh t_vs t_how t_length b_length ans_length ans_code b_code
    tag_deep tag_ml tag_prob tag_applied tag_concept tag_code'''.split()
VIEWS = 'nques fame_rec note_rec fame_wt note_wt pop_wt'.split()
COMPACT = '''age base em85 em240 em600 qbase eu600 qscore atotal usilent
    ratio ratio_a trend qinit ainit ans acc ansrate cmrate inrate in_recent
    cm in amax ashare alast qlast ulast q0 bountylast answered close anslast
    ans_old qtaker ataker r_qo r_ao r_qa r_qday r_aday r_unday r_an recent30
    burstfrac'''.split() + TEXT + VIEWS
RICH = '''age base em85 em240 em600 qbase eq240 eq600 ea240 ea600 eb240 eb600
    eu240 eu600 qclean aclean usilent both ratio ratio_a trend qinit ainit
    qtotal atotal ans acc amax ashare in inrate cm cmrate edit edday qlast
    alast ulast q0 bountylast qscore answered close anslast ans_old qtaker
    ataker r_qo r_ao r_qa r_qday r_aday r_unday r_an r_trend r_drift r_aratio
    r_qratio recent30 periods91 burstfrac netratio yearback_u'''.split() + TEXT + VIEWS
CONTEXT = '''tg_interest tg_popular tg_ratio tg_moment tg_season tg_demand
    tg_recent tt_interest tt_popular tt_ratio tt_moment tt_season tt_demand
    tt_recent tt_rare tt_freq'''.split()
DETAIL = '''ansrate inlast linkday t_soft t_specific b_math t_maths t_ask r_ed
    r_ed1 cma cmold cmlast ansold closed_now qdown adown qboost aboost qulast
    r_together fromvisits tovisits accup'''.split()


@dataclass(frozen=True)
class Config:
    cols: list
    augmented: bool = False
    calendar: bool = False
    recency: int = 1100
    crps: float = 0.
    gru: bool = True
    repeats: int = 4


class ReaderNet(nn.Module):
    def __init__(self, nx, ns, cfg):
        super().__init__()
        self.tab = nn.Sequential(nn.Linear(nx, 48), nn.SiLU(), nn.Dropout(.22))
        self.gru = nn.GRU(ns, 24, batch_first=True) if cfg.gru else None
        self.join = nn.Sequential(nn.Linear(72 if cfg.gru else 48, 48), nn.SiLU(),
                                  nn.Dropout(.22), nn.Linear(48, 5 if cfg.crps else 4))

    def forward(self, x, seq):
        h = self.tab(x)
        if self.gru is not None:
            h = torch.cat([h, self.gru(seq)[1][0]], dim=-1)
        return self.join(h)


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32, device='cuda')


def make_x(df, cols):
    xx = []
    for k in cols:
        x = df[k].to_numpy(dtype=np.float32)
        if k in ['sin','cos','stamp']:
            pass
        elif k.startswith(('eq','ea','eu','em','eb')) or k.endswith('base'):
            x = np.log(.1 + x)
        elif k in ['ratio','trend','ratio_a']:
            x = np.log(x)
        else:
            x = np.log1p(x)
        xx.append(x)
    return tensor(np.array(xx, np.float32).T.copy())


def standardize(x, xt, dims, floor):
    scale, center = torch.std_mean(x, dim=dims)
    scale = scale.clamp(min=floor)
    return ((x-center)/scale).clamp(-5,5), ((xt-center)/scale).clamp(-5,5)


def sequence_tensors(s, st):
    x, xt = tensor(s), tensor(st)
    scale, center = torch.std_mean(x, dim=(0, 1))
    scale = scale.clamp(min=.19)
    return ((x-center)/scale).clamp(-6,6), ((xt-center)/scale).clamp(-6,6)


def base(d):
    return tensor(d.base.values+.055)


def make_targets(d, test, t, cfg):
    # Robustify against a few one-off viral posts. No clipping of predictions.
    y = tensor(np.minimum(d.y.values, 3+1.6*d.base.values+2*np.sqrt(1+d.base.values)))
    b = base(d)
    bt = base(test)
    weight = tensor(np.exp((d.stamp.values-d.stamp.max())/cfg.recency))
    weight *= b.clamp(max=1).pow(.25) / b.clamp(min=1).pow(.25)
    weight /= weight.mean()
    if not cfg.calendar:
        factors = training_factors(d)
        # Estimate periodic effects on a non-overlapping quarterly grid.
        regular = factors[(VAL-factors.index) % HORIZON == 0]
        b = b * tensor(d.stamp.map(factors).values)
        bt = bt * forecast(regular, t)

    # Auxiliary learning: how much organic interest, and what fraction
    # of days with interest see votes on question / answers respectively?
    mature = d.loc[(d.age>365)&(d.base>.4)]
    tot = mature.groupby('stamp')[['y_u','y_q','y_a','base']].sum()
    def by_time(series):
        return tensor(d.stamp.map(series).values)
    bu = base(d)*by_time(tot.y_u/tot.base)
    bq = torch.logit(by_time(tot.y_q/tot.y_u))
    ba = torch.logit(by_time(tot.y_a/tot.y_u))
    u = tensor(d.y_u.values)
    reduce = torch.minimum(torch.ones_like(u), (4+2*bu)/u.clamp(min=1))
    q = tensor(d.y_q.values)*reduce
    a = tensor(d.y_a.values)*reduce
    targets = torch.stack([b.log(), y, bu.log(), bq, ba, u*reduce, q, a, weight], dim=1)
    return targets, bt.log()


def objective(out, targets, bins, cfg):
    b, y, bu, bq, ba, yu, yq, ya, weight = targets.unbind(dim=1)
    log_rate = out[:,0]+b
    primary = log_rate.exp()-y*log_rate
    if cfg.crps:
        # Discrete ranked probability score. Negative binomial with
        # variance = rate * (1+delta), CDF via adjacent mass ratios.
        delta = .04+F.softplus(out[:,4:5]-1.35)
        mu = log_rate[:,None].exp()
        logzero = -mu*torch.log1p(delta)/delta
        logratio = torch.log(mu+delta*bins)-torch.log1p(bins)-torch.log1p(delta)
        logmass = logzero+F.pad(logratio[:,:-1], (1,0)).cumsum(1)
        diff = logmass.exp().cumsum(1) - (y[:,None]<=bins).float()
        primary = (1-cfg.crps)*primary + cfg.crps*1.6*diff.square().sum(1)
    u, q, a = out[:,1]+bu, out[:,2]+bq, out[:,3]+ba
    aux = ((u.exp()-yu*u) + F.softplus(q)*yu-yq*q + .5*(F.softplus(a)*yu-ya*a))
    return ((primary+.35*aux)*weight).mean()


def fit_group(train, future, seq, seq_future, cfg, t, seed):
    """Average log-rates over several initializations and nearby checkpoints."""
    torch.manual_seed(seed)
    cols = cfg.cols + (['sin','cos','stamp'] if cfg.calendar else [])
    x, xt = standardize(make_x(train,cols), make_x(future,cols), 0, .15)
    targets, b_future = make_targets(train, future, t, cfg)
    bins = torch.arange(25, dtype=torch.float32, device='cuda')[None,:]
    vals = []
    for _ in range(cfg.repeats):
        net = ReaderNet(x.shape[1], seq.shape[-1], cfg).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.15, fused=True)
        for step in range(1,401):
            idx = torch.randint(len(train), (3072,), device='cuda')
            opt.zero_grad(set_to_none=True)
            out = net(x[idx], seq[idx] if cfg.gru else None)
            loss = objective(out, targets[idx], bins, cfg)
            loss.backward()
            opt.step()
            if step in (250,300,350,400):
                with torch.no_grad():
                    net.eval()
                    vals.append(net(xt,seq_future)[:,0]+b_future)
                    net.train()
    return torch.stack(vals).mean(0).exp().cpu().numpy()
