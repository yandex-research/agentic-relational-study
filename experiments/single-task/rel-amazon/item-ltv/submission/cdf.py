"""Nonparametric ordinal model: binary probability of exceeding each cut."""
import numpy as np
import torch

from torch.nn import functional as F
from net import MLP, init_torch, weight


BOUND = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 28, 34, 41, 49, 59, 71, 85, 102, 122, 147, 176, 212, 254, 305, 366, 439, 527, 632, 759, 910, 1092, 1311, 1573, 1888, 2265, 2718, 3262, 3914, 4697], dtype='float32')+.5

def train_cdf(X, V, z, v, seed=0, bs=2048, epochs=15, lr=.003, deg=0., power=.1, init=None, traffic=None, default_scale=.85, threshold_deg=.28, **arch):
    init_torch(seed)
    net = MLP(X.shape[1], output=len(BOUND), **arch).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.025, fused=True)
    b = init(z, traffic, True) if init else np.zeros(len(X))
    bv = init(v, traffic, False) if init else np.zeros(len(V))
    sides = torch.tensor(np.stack((z['y'], weight(z, deg, power), b), 1), device='cuda', dtype=torch.float32)
    n = len(X);nb = n//bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs*nb, pct_start=.1, cycle_momentum=False, div_factor=8, final_div_factor=10)
    vals = torch.from_numpy(BOUND).cuda()
    cut = vals.log()[None, :]
    bd = BOUND[None, :]
    widths = np.gradient(np.log(BOUND))*(BOUND**threshold_deg)
    ws = torch.tensor(widths/widths.mean(), device='cuda')
    out = []
    for i in range(epochs):
        net.train()
        for idx in torch.randperm(n, device='cuda')[:nb*bs].view(nb, bs):
            x = X.index_select(0, idx)
            y, w, a = sides.index_select(0, idx).T
            opt.zero_grad(set_to_none=True)
            logit = net(x)+(a[:, None]-cut)/default_scale
            err = (F.binary_cross_entropy_with_logits(logit, (y[:, None]>vals).float(), reduction='none')*ws*w[:, None]).mean()
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if i >= epochs-4:
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(x) for x in V.split(32768)]).cpu().numpy()
            logits += (bv[:, None]-np.log(bd))/default_scale
            logits = np.sort(logits, axis=1)[:, ::-1]
            # Interpolate where P(Y >= k) crosses .5
            id1 = np.arange(len(V))
            ix = np.maximum(0, (logits >= 0).sum(axis=1)-1).clip(0, logits.shape[1]-2)
            vs = logits[id1, ix]
            ratio = vs/(vs-logits[id1, ix+1]+.0001)
            loc = np.log(BOUND[ix])+(np.log(BOUND[ix+1])-np.log(BOUND[ix]))*ratio
            out.append(np.exp(loc.clip(0, 8.6)))
    return np.stack(out)
