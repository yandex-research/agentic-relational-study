"""Small neural ensembles with optional review-event encoder."""
import numpy as np
from data import WORK, log
import torch
from torch import nn
from torch.nn import functional as F


class BatchDense(nn.Module):
    """One shared dense matrix, modulated by a learned rank-one mask per ensemble member."""

    def __init__(self, ni, no, heads, first=False):
        super().__init__()
        self.proj = nn.Linear(ni, no, bias=False)
        self.r = nn.Parameter(torch.ones(heads, ni))
        self.s = nn.Parameter(torch.ones(heads, no))
        self.bias = nn.Parameter(torch.zeros(heads, no))
        if first:
            with torch.no_grad():
                self.r.bernoulli_().mul_(2).sub_(1.)

    def forward(self, x):
        return self.proj(x*self.r)*self.s + self.bias


class Pool(nn.Module):
    """Concatenate attention pooling, length-scaled sum, and most recent token."""

    def __init__(self, nin):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(nin, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.rank = nn.Linear(64, 8)

    def forward(self, x):
        bs, l, _ = x.shape
        mask = x[:, :, 0:1]
        e = self.encode(x)
        a = (self.rank(e).float().clamp(-8, 8) - 100*(1 - mask)).softmax(1)
        z = torch.sum(e.view(bs, l, 8, -1)*a.unsqueeze(-1), dim=1).view(bs, -1)
        return torch.cat([z, (e*mask).sum(1)/mask.sum(1).clamp(min=1).sqrt(), e[:, 0]], -1)


class Predictor(nn.Module):
    def __init__(self, nin, nout=6, events=0, hidden=256, depth=3, heads=1, dropout=.2):
        super().__init__()
        if events > 0:
            self.pool = Pool(events)
            self.norm = nn.BatchNorm1d(64*3)
            nin += 64*3
        else:
            self.pool = None
        self.layers = nn.ModuleList()
        for i in range(depth):
            lin = nn.Linear(nin, hidden) if heads == 1 else BatchDense(nin, hidden, heads, i == 0)
            self.layers.append(nn.Sequential(lin, nn.SiLU(), nn.Dropout(dropout)))
            nin = hidden
        self.out = nn.Linear(nin, nout) if heads == 1 else BatchDense(nin, nout, heads)

    def forward(self, x, events=None):
        if self.pool is not None:
            x = torch.cat([x, self.norm(self.pool(events).float())], -1)
        x = x[:, None, :]
        for layer in self.layers:
            x = layer(x)
        return self.out(x).float()


@torch.no_grad()
def normalize(train, test, kind='hybrid', sample_size=80000):
    # The reference sample, binning, means, and scales use training features only.
    a = torch.as_tensor(train.to_numpy(), device='cuda').contiguous()
    b = torch.as_tensor(test.to_numpy(), device='cuda').contiguous()
    ref = a[torch.randperm(len(a), device='cuda')[:sample_size]].clone()
    def logscale(x):
        return torch.sign(x)*torch.log1p(torch.abs(x))
    def center(x):
        return (x.mean(0), x.std(0).clamp(min=1.e-6))
    def standard(x, params):
        return ((x - params[0])/params[1]).clamp(-4, 4)
    stats = center(logscale(ref))
    if kind != 'log':
        grid = ref.sort(0).values[::max(1, len(ref) // 256)].T.contiguous()
        q = len(grid[0])
        inv = torch.arange(2*q + 1, device='cuda').float()/q - 1
        inv = 1.414214*torch.erfinv(inv.clamp(-.996, .996))
        def quant(x):
            z = x.T.contiguous()
            u = torch.searchsorted(grid, z, right=True,
                out_int32=True) + torch.searchsorted(grid, z, right=False, out_int32=True)
            return inv[u].T
        qstats = center(quant(ref))
    def transform(x):
        z = standard(logscale(x), stats)
        if kind != 'log':
            qz = standard(quant(x), qstats)
            if kind == 'quantile':
                return qz
            z = z*.5 + qz*.5
        return z
    for dest in [a, b]:
        for chunk in dest.split(65536):
            chunk.copy_(transform(chunk))
    return a, b


def load_sequences(ts, kind="e"):
    seq = [np.load(WORK/f'{kind}{t}.npy', mmap_mode='r') for t in ts]
    out = torch.empty((sum(len(x) for x in seq), *seq[0].shape[1:]), device='cuda', dtype=torch.float16)
    j = 0
    for x in seq:
        out[j:j + len(x)].copy_(torch.from_numpy(x.copy()))
        j += len(x)
    return out


def prepare_neural(train, test, ts, v, decay=650, kind='hybrid', events=False, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32 = True
    x, xt = normalize(train, test, kind)
    ylist = [np.load(WORK/f'z{t}.npy') for t in ts]
    w = np.concatenate([np.full(len(y), 2**((t - v)/decay), 'f') for t, y in zip(ts, ylist)])
    w = torch.tensor(w/w.mean(), device='cuda')
    y = torch.tensor(np.concatenate(ylist), device='cuda')
    s = load_sequences(ts, "panel" if events == "panel" else "e") if events else None
    st = load_sequences([v], "panel" if events == "panel" else "e") if events else None
    torch.cuda.empty_cache()
    return x, xt, y, w, s, st


def fit_neural(data, seed=0, events=False, epochs=10, batch=4096, lr=.002, wd=.05, aux=.25,
    dt_index=None, shift=0., **kwargs):
    torch.manual_seed(seed)
    x, xt, y, w, s, st = data
    if not events:
        s = st = None
    log('network:', kwargs, 'events', events, 'epochs', epochs, 'aux', aux, tuple(x.shape))
    net = Predictor(x.shape[1], events=s.shape[2] if events else 0, **kwargs).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd, fused=True)
    weights = torch.tensor([1, aux, aux*.8, aux*.6, aux*.7, aux*.7], device='cuda')
    steps = len(x) // batch*epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1,
        div_factor=10., final_div_factor=4., cycle_momentum=False)
    collect = []
    if dt_index is not None:
        groups = torch.as_tensor(dt_index, dtype=torch.long, device='cuda')
        n_groups = int(groups.max().item()) + 1
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x), device='cuda')[:len(x) // batch*batch].view(-1, batch):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = net(x[idx], s[idx].float() if events else None)
                if dt_index is not None and shift:
                    # Profiling out most of the time-specific intercept in the training loss.
                    # No dependence on validation or inference data.
                    with torch.no_grad():
                        prob = out.detach().sigmoid().mean(1)
                        terms = torch.cat([y[idx] - prob, prob*(1 - prob)], -1)
                        sums = torch.zeros(n_groups, 12, device='cuda').index_add_(0, groups[idx], terms)
                        offset = (sums[:, :6]/(sums[:, 6:] + 2)).clamp(-1., 1.)[groups[idx]]
                    out = out + shift*(offset - offset.mean(0))[:, None, :]
                losses = F.binary_cross_entropy_with_logits(out, y[idx, None, :].expand_as(out), reduction='none')
                loss = (losses*w[idx, None, None]*weights).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        # Average forecasts from the second half of the training schedule.
        if epoch >= epochs // 2:
            net.eval()
            with torch.no_grad():
                out = torch.cat([net(xt[i:i + batch],
                    st[i:i + batch].float() if events else None).mean(1) for i in range(0, len(xt), batch)])
                pred = out.cpu().numpy()
                collect.append(pred)
    return np.mean(collect, axis=0)
