"""Common supervised tabular models, transformations and objectives."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from table import base


def init_torch(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(5)
    torch.set_float32_matmul_precision('high')


def shortlist(z):
    fields = '''
        author_n author_c91 author_cnt author_c28 author_maxcnt author_maxmax91 author_maxc91 author_mean
        author_med author_avn author_r7 author_active author_lastage author_lastmax91 author_init91max820
        author_max91avg365 author_max91avg820 author_yr author_n820 author_trend author_trend28
        author_vr4096 author_sameauth4096 author_ryrmax author_maxinit91 author_init30avg820 series_n
        series_max91 series_c91 same_n loc64size loc64age loc64rate loc64init loc64big loc9d91 loc9new
        loc9log price price_n page p99 priced fiction child romance novels health craft faith tech thrill
        teen sf titlelen volume parenlen t_xmas t_diet t_cal t_guide t_color t_series t_novel t_audio t_box
        t_romance t_edition d_best d_times d_press d_fiction d_html desclen authorlen authsize sersize
        mainsize near_fiction near_price near_page near_authsize
        '''.split()
    return fields


def basic_cols(z):
    # Compact trend and review panel without high-variance individual lags
    fields = '''
        age cnt r1 r2 r3 r5 r10 r20 r50 a2 a5 a20 qt1 qt5 qt10 qt25 qt50 qt75 qt90 qt95 qt99 c1 c2 c3 c5 c7
        c10 c14 c21 c28 c42 c56 c70 c91 c112 c140 c182 c273 c365 c545 c730 c1095 v7 v28 v91 u7 u28 u91
        firstv first3 first10 firstweek5 firststar rv init7 init30 init91 earlyv maxgap gaplag max7 p7 max28
        p28 max91 p91 max7r p7r s91 s42 t91 sratio spct q1 q2 q3 q4 q7 m1 m2 week1 days4096 days91 days28
        peaklag91 peaklag4096 peak91 peak4096 crowd4096 peakpct4096 dmean91 dmean4096 dmean28 dsd91 dsd4096
        busy_q busy_m busy_w hhi_m e5 ev5 acc5 e12 ev12 acc12 e25 ev25 acc25 vel25 e48 ev48 acc48 vel48 e90
        ev90 acc90 vel90 e175 ev175 acc175 vel175 e350 ev350 acc350 e730 ev730 delta7v28 delta28v91
        delta91v365 frac91 frac365 maxfrac maxfrac28 base rate4 burst density density28
        '''.split()
    for i in [28, 91, 4096]:
        fields.extend(f+str(i) for f in 'vr adjr low hi len short star arc free promo kindle series wait past batch upop uage other ufree sameauth gift movie author rec hype quality ugood uv'.split())
    return fields+shortlist(z)


def bias(z, traffic, train=True):
    b = base(z);off = np.log(b)
    if traffic is not None:
        off = off+traffic.offset(z, train)
    return off


def tensorize(z, cols, device='cuda', transform=True):
    n = len(z['age']);k = len(cols)
    out = torch.empty((n, k), device=device)
    for start in range(0, n, 400000):
        end = min(start+400000, n)
        x = torch.from_numpy(np.stack([z[c][start:end] for c in cols]).astype('float32', copy=False)).to(device)
        if transform:
            x = x.sign()*x.abs().log1p()
        out[start:end] = x.T
    return out

def normalize(x, xv):
    # Standardize using the training fold only
    sd, m = torch.std_mean(x[::5], dim=0)
    sd = sd.clamp_min(.055)
    x.sub_(m).div_(sd).clamp_(-6, 6)
    xv.sub_(m).div_(sd).clamp_(-6, 6)


def design(z, v, cols):
    X = tensorize(z, cols)
    V = tensorize(v, cols)
    normalize(X, V)
    return X, V


class MLP(nn.Module):
    def __init__(self, width, layers=3, dim=256, drop=.15, output=2, res=False):
        super().__init__()
        self.res = res
        self.blocks = nn.ModuleList()
        for k in range(layers):
            lin = nn.Linear(dim if k else width, dim)
            self.blocks.append(nn.Sequential(lin, nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(p=drop)))
        self.out = nn.Linear(dim, output)
    def forward(self, x):
        for k, layer in enumerate(self.blocks):
            h = layer(x)
            x = x+h if self.res and k else h
        return self.out(x)

def loss_fn(pred, b, y, loss):
    mu = pred[:, 0]+b
    e = (mu-torch.log(y))
    if loss == 'mse':return e**2
    if loss == 'smooth':
        # Huber approximation to absolute error on log count
        return F.smooth_l1_loss(mu, torch.log(y), reduction='none', beta=.27)
    if loss == 'ordinal':
        # Discretized logistic, with a bottom bin extending to -infinity.
        s = F.softplus(pred[:, 1]-.7)+.035
        hi = (torch.log(y+.5)-mu)/s
        lo = (torch.log(y-.5)-mu)/s
        # -log(sigmoid(hi)-sigmoid(lo))
        return F.softplus(-hi)+torch.where(y>1, F.softplus(lo)-torch.log(-torch.expm1(lo-hi)), 0.)
    raise ValueError(loss)


def weight(z, deg=.32, power=0.):
    # No target-dependent weights
    w = ((base(z) if 'e48' in z else np.ones_like(z['age']))**deg).clip(.5, 8)
    w = w*(np.maximum(1, z['price']).clip(max=35)/12)**power
    return w/w.mean()


def train(X, V, z, v, traffic=None, seed=0, epochs=8, bs=4096, lr=.003, deg=.32, power=0., loss='ordinal', init=bias, verbose=False, **arch):
    init_torch(seed)
    tic = time.time()
    net = MLP(X.shape[1], **arch).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.025, fused=True)
    b = init(z, traffic, True)
    bv = init(v, traffic, False)
    sides = torch.tensor(np.stack((z['y'], weight(z, deg, power), b), 1), device='cuda', dtype=torch.float32)
    n = len(X);nb = n//bs
    steps = epochs*nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.09, cycle_momentum=False, div_factor=8, final_div_factor=10)
    out = []
    for i in range(epochs):
        net.train()
        for idx in torch.randperm(n, device='cuda')[:nb*bs].view(nb, bs):
            x = X.index_select(0, idx)
            y, w, a = sides.index_select(0, idx).T
            opt.zero_grad(set_to_none=True)
            p = net(x)
            err = (loss_fn(p, a, y, loss)*w).mean()
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(x) for x in V.split(32768)]).cpu().numpy()
            yhat = np.exp(np.clip(pred[:, 0]+bv, 0, 9))
        out.append(yhat)
        if verbose:
            y = v['y']
            m = np.abs(y-np.rint(yhat))
            print(i+1, round(time.time()-tic, 2), round(err.item(), 4), round(np.mean(m*v['price']), 5), round(np.mean(m), 5), flush=True)
    return np.stack(out)
