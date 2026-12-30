"""A two-tower model of review trajectories and tabular covariates."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import time
import numpy as np
import torch
from torch import nn

import polars as pl

from net import init_torch, weight, loss_fn
from behavior import trajectory_file, behavior_file, WINS
from releases import launch_file
from rates import baseline
from warm import warm_table, warm_cols


def history_table(t, train=True, cohort='chrono', release=True):
    z = pl.concat([warm_table(t, train, 'catalog'), pl.read_parquet(behavior_file(t, train))], how='horizontal')
    if cohort == 'chrono':
        z = z.filter((pl.col('age') >= 0)&((pl.col('age')<240)|(pl.col('c91') >= 4)))
    elif cohort == 'early':
        z = z.filter((pl.col('age') >= 0)&(pl.col('age') <= 365))
    elif cohort == 'all':
        z = z.filter(pl.col('age') >= 0)
    if release:
        keep = 'pr_main pr_log pr_maj pr_peak pr_rel pr_n pr_lastmain pr_hitlog pr_titlelog pr_mainlog pr_timemean pr_mainmean pr_titlemean pr_hitmean pr_focus pr_act pr_hitq1 pr_hitvr4096 pr_hitsameauth4096 pr_hitmax7 pr_titleinit7 pr_maj pr_nbig pr_skew imp95main imp95huge imp95adjpeak rec95initial rec95huge sim_market sim_strong sm_collector sm_intl sm_commercial sm_short sm_reissue'.split()
        rl = pl.read_parquet(launch_file(t, train))
        cols = [c for c in rl.columns if c in keep or c == 'pid']
        z = z.join(rl.select(cols), on='pid', how='left', maintain_order='left').fill_null(0)
    return z

def chrono_columns(z, wide):
    tab = warm_cols(z)
    graph = [c for c in z if c.startswith(('gr_', 'tx_', 'mail', 'rush'))]
    launch = [c for c in z if c.startswith(('pr_', 'imp', 'rec95', 'sim_', 'sm_'))]
    if wide:
        return list(dict.fromkeys(tab+graph+launch))
    # Smaller subset when the model also has access to the full curves.
    fields = '''
        cnt age firstv first3 firstweek5 firststar first10 r1 r3 r5 r10 r20 rv qt1 qt5 qt10 qt25 qt50 qt75
        qt90 qt95 qt99 c1 c3 c7 c14 c28 c56 c91 c182 c365 c730 q1 q2 q3 q7 sratio spct init7 init30 init91
        max7 max28 max91 p7 p28 p91 max7r p7r peak4096 peaklag4096 dmean91 dsd91 dmean4096 dsd4096 days28
        days91 days4096 busy_q busy_m e12 e25 e48 e90 e175 e350 ev25 ev48 ev90 acc12 acc48 acc175 vel25
        vel90 rate4 base maxfrac density frac365 author_n author_mean author_avn author_c91 author_cnt
        author_c28 author_yr author_n820 author_max91avg820 author_init91max820 author_maxmax91
        author_active author_latest author_trend author_vr4096 author_sameauth4096 series_n series_c91
        loc64size loc64init loc64age loc64big price p99 priced page authsize fiction child romance novels
        health craft faith tech thrill teen sf titlelen volume t_xmas t_diet t_guide t_color t_series
        t_novel t_audio t_box t_romance t_edition d_best d_times d_press d_html desclen near_fiction
        near_price
        '''.split()
    for i in [91, 4096]:
        fields.extend(f+str(i) for f in 'vr adjr low hi len short star arc free promo kindle series wait past batch upop uage other ufree sameauth gift movie author rec hype quality ugood uv'.split())
    return fields+[c for c in tab if c.startswith(('seas_', 'prev_', 'prior', 'rel_', 'racc', 're1', 're2', 're4', 're9', 'cvel', 'pctl', 'dyn_age', 'authlaunch', 'lag_v', 'rvquick'))]+[c for c in graph if c.endswith('4096')]+launch

def get_trajectories(dates, tr, z, train):
    # 16 raw statistics for nonoverlapping bins, denser near the cutoff.
    # Add common-market strength separately for each bin.
    pieces = [];vol = []
    for t in dates:
        with np.load(trajectory_file(t, train)) as h:
            pieces.append(h['hist'])
            ii = h['ids']
        ix = t-np.r_[0, WINS]
        u = tr.cum[ix]
        vr = ((u[:-1]-u[1:])/np.diff(-ix)[:, None])/tr.avg(t, 91)
        vol.append(vr.T[tr.sg[ii]].astype('float16'))
    raw = np.concatenate(pieces, axis=0)
    exp = np.concatenate(vol, axis=0)
    assert len(raw) == len(z['age']) and np.max(np.abs(raw[:, 0:23, 0].astype('float32').sum(axis=1)-z['c91']))<6
    return raw, exp

def trajectory_inputs(z, raw, exp):
    N = len(raw)
    s = len(WINS)
    device = 'cuda'
    left = torch.tensor(np.r_[0, WINS[:-1]], dtype=torch.float32, device=device)
    dur = torch.tensor(np.diff(np.r_[0, WINS]), dtype=torch.float32, device=device)
    out = torch.empty((N, s, 24), dtype=torch.float16, device=device)
    for i in range(0, N, 65536):
        j = slice(i, i+65536)
        seq = torch.as_tensor(raw[j], device=device).float()
        v = torch.as_tensor(exp[j], device=device).float().clip(.35, 2.4)
        age = torch.tensor(z['age'][j], device=device)[:, None]+1
        rate = torch.as_tensor(z['prior_rate'][j], device=device)[:, None]/91
        n = seq[:, :, 0]
        w = seq[:, :, 1]
        a = seq[:, :, 2]
        d = torch.minimum(dur, (age-left).clamp(min=0))
        n_ref = rate*(d+.1)*(v**.8)
        delta = (n-n_ref)/(n_ref+1).sqrt()
        def centered(l, b, scale=1):
            return (seq[:, :, l]-n*b)/((n+1)*scale)
        def rel(l):
            return torch.log1p(seq[:, :, l])-torch.log1p(n_ref)
        data = [torch.log1p(n), torch.log1p(w), torch.log1p(n-w), torch.log1p(a), rel(0), rel(1),
              torch.asinh(delta), centered(1, .75, .3), centered(2, .25, .3), centered(3, 4.35, .8), centered(4, 5.1, 1.3),
              centered(5, .1, .25), centered(6, .03, .15), centered(7, 2, 1.5), centered(8, .4, .7), centered(9, 3.8, 1.5),
              centered(10, .25, .6), centered(11, .06, .12), centered(12, 4.6, 1.3), centered(13, .3, .3),
              seq[:, :, 14]/dur, torch.log1p(seq[:, :, 15]), v.log(), d/dur]
        out[j] = torch.stack(data, -1).clamp_(-6, 6)
    return out

class Chrono(nn.Module):
    def __init__(self, width, dim=256, drop=.20, channels=64, conv=True):
        super().__init__()
        self.conv = conv
        c = channels
        self.encode = nn.Sequential(nn.Linear(24, c), nn.SiLU(), nn.Linear(c, c), nn.SiLU())
        if conv:
            self.conv1 = nn.Sequential(nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.SiLU(), nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.SiLU())
        self.out = nn.Linear(c, 12)
        self.tab = nn.Sequential(nn.Linear(width, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(p=drop))
        self.combined = nn.Sequential(nn.Linear(dim+len(WINS)*12, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(p=drop),
                                    nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(p=drop), nn.Linear(dim, 2))
    def forward(self, x, s):
        a = self.tab(x)
        h = self.encode(s.float())
        if self.conv:
            h = h+self.conv1(h.transpose(1, 2)).transpose(1, 2)
        u = self.out(h).flatten(1)
        return self.combined(torch.cat([a, u], 1))


def fit(X, V, S, R, z, v, tr, seed=0, epochs=7, bs=4096, lr=.003, deg=.27, loss='smooth', verbose=False, **arch):
    init_torch(seed)
    tic = time.time()
    net = Chrono(X.shape[1], **arch).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.025, fused=True)
    b = baseline(z, tr, True)
    bv = baseline(v, tr, False)
    sides = torch.tensor(np.stack((z['y'], weight(z, deg, .12), b), 1), device='cuda', dtype=torch.float32)
    n = len(X);nb = n//bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs*nb, pct_start=.1, cycle_momentum=False, div_factor=8, final_div_factor=10)
    out = []
    for i in range(epochs):
        net.train()
        for idx in torch.randperm(n, device='cuda')[:nb*bs].view(nb, bs):
            x = X.index_select(0, idx)
            s = S.index_select(0, idx)
            y, w, a = sides.index_select(0, idx).T
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                p = net(x, s)
            err = (loss_fn(p.float(), a, y, loss)*w).mean()
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(x, s) for x, s in zip(V.split(4096), R.split(4096))]).cpu().numpy()
            yhat = np.exp(np.clip(pred[:, 0]+bv, 0, 9))
        out.append(yhat)
        if verbose:
            y = v['y']
            m = np.abs(y-np.rint(yhat))
            print(i+1, round(time.time()-tic, 2), round(err.item(), 4), round(np.mean(m*v['price']), 5), round(np.mean(m), 5), flush=True)
    return np.stack(out)
