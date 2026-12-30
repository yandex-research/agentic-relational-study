"""Distributional models and learning loop for LTV.

The desired point estimate is a median. Estimate the probability of exceeding
many amounts, including zero, rather than regressing a conditional mean.
"""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Higher resolution around common book prices and where the median often lies.
GRID = [0, 2, 4, 5, 6, 6.99, 7.99, 8.99, 9.99, 10.99, 11.99, 12.99, 13.99,
        14.99, 16, 17, 18, 19.99, 22, 24, 26, 28, 30, 32, 35, 38, 41, 44,
        47, 50, 54, 58, 62, 67, 72, 78, 84, 91, 99, 108, 118, 129, 141, 154,
        168, 184, 202, 222, 244, 268, 300, 340, 390, 460, 540, 650, 800, 1000,
        1300, 1800, 2500, 3500, 5000, 7500]


def amount(p, scale, q=.50):
    """Linear interpolation at a quantile of a (possibly adjusted) distribution."""
    grid = torch.tensor(GRID, device=p.device, dtype=torch.float32)
    t = 1 - q
    cut = t.reshape(-1, 1) if torch.is_tensor(t) else t
    count = (p >= cut).sum(1)
    k = (count - 1).clamp(min=0, max=len(GRID)-2)
    i = torch.arange(len(p), device=k.device)
    w = ((p[i,k]-t) / (p[i,k]-p[i,k+1]).clamp(min=1e-6)).clip(0,1)
    return torch.where(count == 0, 0, (grid[k]*(1-w) + grid[k+1]*w) * scale)


def configure(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False


def rates(c):
    # Multi-scale daily review rate and review-day rate. Partly downweight
    # multiple reviews on a single day when estimating a sustained intensity.
    n = 91*(.15*c('en_45')/45 + .5*c('en_95')/95 + .35*c('en_210')/210)
    b = 91*(.15*c('eday_45')/45 + .5*c('eday_95')/95 + .35*c('eday_210')/210)
    m = (n*.70 + b*.30) * c('price_est')
    return n, b, m


def representation(x, cols):
    def c(key):
        return x[:, cols[key]]
    n, b, m = rates(c)
    # Let scarce high-volume users share thresholds with the rest of the
    # data. For most people, scale=1, so that price points are preserved.
    scale = (m/70).clamp(min=1.)
    n, b = n.log1p(), b.log1p()
    extra = [n, b, scale.log(), n-b, ((c('n_9999')-5).abs()+1).log()]
    for key, top in [('n_9999',10), ('n_91',5)]:
        extra.extend(c(key) == i for i in range(1,top+1))
    # Coarse nonlinear basis for the customer cohorts and key relationships.
    bounds = [1800000,1500000,1200000,900000,700000,500000,200000,100000,50000,10000]
    extra.extend(c('cust') > j for j in bounds)
    extra.append(c('cust') / 600000)
    extra.extend([c('nn_dist') == 1, c('nn_dist') > 9, c('nn_right') == 1,
                  c('nn_rel') > 35, c('nn_dt') > 300])
    extra.extend(c(f'cx_match_{k}') == 0 for k in [6,24,96,384])
    extra.extend(c(f'cx_young_r_{k}')/(c(f'cx_mass_r_{k}')+.2) for k in [6,24,96,384])
    assert len(extra) == 44
    z = x.sign() * x.abs().log1p()
    return torch.cat((z, torch.stack(extra,1)),1), scale


class Examples:
    """GPU arrays for shuffling and fitting. Scale features on training data only."""
    def __init__(self, tables, v, names):
        n = sum(len(y) for x,y in tables)
        cols = {k:i for i,k in enumerate(names)}

        def make(x):
            x = torch.tensor(x, device='cuda', dtype=torch.float32)
            return representation(x, cols)

        self.y = torch.tensor(np.concatenate([y for x,y in tables], axis=0),
                              device='cuda', dtype=torch.float32)
        self.scale = torch.empty((n,), device='cuda')
        self.aux = None
        self.x = torch.empty((n, len(names)+44), device='cuda', dtype=torch.float16)
        pos = 0
        for x,_ in tables:
            xi, si = make(x)
            self.x[pos:pos+len(x)] = xi
            self.scale[pos:pos+len(x)] = si
            pos += len(x)
        sd, mu = torch.std_mean(self.x[::13].float(), dim=0)
        sd.clamp_(min=.05)
        assert torch.isfinite(sd).all()

        def normalize(x):
            return x.float().sub_(mu).div_(sd).clip_(-6,6)

        for chunk in self.x.split(300000):
            chunk.copy_(normalize(chunk))
        self.v, self.vscale = make(v)
        self.v = normalize(self.v.half())
        self.grid = torch.tensor(GRID, device='cuda')
        self.yb = self.y[:,0,None] > self.grid * self.scale[:,None]
        self.weights = torch.ones_like(self.grid)
        self.weights[0] = 10
        print('training', self.x.shape, flush=True)


class MLP(nn.Module):
    def __init__(self, n, out, drop=.25, units=(384,256,128), activation=nn.SiLU):
        super().__init__()
        layers = []
        for h in units:
            layers.extend([nn.Linear(n,h,bias=False), nn.BatchNorm1d(h),
                           activation(), nn.Dropout(drop)])
            n = h
        self.fun = nn.Sequential(*layers, nn.Linear(n,out))

    def forward(self, x, more=None):
        return self.fun(x)


def curve(logits, kind):
    """Map all three parameterizations to the same survival curve."""
    z = logits.float()
    if kind == 'ordinal':
        return z.sigmoid()
    if kind == 'mass':
        return z.softmax(1)[:,1:].flip(1).cumsum(1).flip(1)
    if kind == 'cond':
        pos = z[:,:1].sigmoid()
        return pos * torch.cat((torch.ones_like(pos), z[:,1:].sigmoid()),1)
    raise ValueError(kind)


def criterion(logits, targets, wt, kind):
    targets = targets.float()
    if kind == 'ordinal':
        # Individual exceedance probabilities at the thresholds.
        z = F.binary_cross_entropy_with_logits(logits.float(), targets, weight=wt, reduction='none')
        return z.mean(1)
    if kind == 'mass':
        # Discrete density with a small likelihood term alongside the CDF loss.
        prob = curve(logits,kind).clamp(2.e-6,1-2.e-6)
        ce = F.cross_entropy(logits.float(), targets.sum(1).long(), reduction='none')
        bce = F.binary_cross_entropy(prob, targets, weight=wt, reduction='none').mean(1)
        return bce + ce*.05
    if kind == 'cond':
        # Hurdle model. Only positive-LTV examples train the conditional part.
        z = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='none')
        return (z[:,0]*22 + z[:,1:].sum(1)*targets[:,0]) / len(GRID)
    raise ValueError(kind)


def run_nn(data, epochs=5, lr=.003, batch=8192, drop=.30, seed=0, weight=.45,
           units=(384,256,128), kind='ordinal', construct=MLP, callback=None,
           activation=nn.SiLU, lr_start=.12):
    configure(seed)
    t = time.time()
    x = data.x
    out = len(GRID) + int(kind == 'mass')
    model = construct(x.shape[1],out,drop=drop,units=units,activation=activation).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, weight_decay=.03)
    steps = len(x) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, epochs=epochs, steps_per_epoch=steps, pct_start=lr_start, final_div_factor=10)
    # A modest weight for high-rate histories, not based on the unknown outcome.
    w = data.scale.clip(1,10)**weight
    for ep in range(epochs):
        model.train()
        total = 0
        for i in torch.randperm(len(x), device='cuda')[:batch*steps].view(-1,batch):
            more = data.aux.batch(i)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(x[i].float(), more)
            z = criterion(o, data.yb[i], data.weights, kind)
            loss = (z*w[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            total += loss.detach()
        if callback is not None or ep == epochs-1:
            model.eval()
            with torch.no_grad():
                # Frozen normalization & dropout; evaluate each example independently.
                pp = []
                for j in range(0,len(data.v),4096):
                    more = data.aux.evaluate(j,j+4096)
                    v = data.v[j:j+4096]
                    size = len(v)
                    if size < 4096:
                        # Keep the inference shapes fixed even on the last chunk.
                        v = F.pad(v,(0,0,0,4096-size))
                        more = F.pad(more,(0,0,0,0,0,4096-size))
                    pp.append(curve(model(v,more), kind)[:size])
                p = torch.cat(pp)
            if callback:
                callback(ep+1,p,total.item()/steps,time.time()-t)
    print('model', kind, seed, 'loss', round(total.item()/steps,6), f'{time.time()-t:.1f}s', flush=True)
    return p
