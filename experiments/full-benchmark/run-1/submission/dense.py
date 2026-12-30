"""Small dense NN ensembles on the relational feature matrices."""
from common import *
import torch
from torch import nn
from torch.nn import functional as F

# Quantile features on a training sample; the forecast rows are only transformed.
# Tied values use mid-ranks. This gives a smooth scale for very long-tailed
# features, while preserving indicators and median splits of counts.


def encode(x, z, kind, device='cuda', host=False):
    rng = np.random.default_rng(seed + 127)
    ind = rng.choice(len(x), min(len(x), 32768), replace=False)
    cut = torch.as_tensor(np.asarray(x[ind], dtype='float32'), device=device).T.contiguous()
    cut = torch.nan_to_num(cut, nan=-1.).clamp(-1e10, 1e10)
    if kind == 'rank':
        a = cut.sort(dim=1).values[:, ::max(1, cut.shape[1] // 1024)].contiguous()
        scale = lambda v: (torch.searchsorted(a, v, right=False, out_int32=True) + torch.searchsorted(a, v,
            right=True, out_int32=True)).float() / a.shape[1] - 1
        def trans(v):
            return torch.erfinv(scale(v).clamp(-.9995, .9995))
    elif kind == 'normal':
        scale = cut.abs().median(1, keepdim=True).values.clamp(.01, 100.)
        def trans(v):
            return torch.asinh(v / scale)
    else:
        raise ValueError(kind)
    ss = trans(cut)
    mu = ss.mean(1, keepdim=True)
    sd = ss.std(1, keepdim=True).clamp(.05)

    def prep(data, storage):
        out = torch.empty(data.shape, device=storage, dtype=torch.bfloat16)
        for start in range(0, len(data), 16384):
            v = torch.as_tensor(np.asarray(data[start:start + 16384], dtype='float32'), device=device).T.contiguous()
            v = trans(torch.nan_to_num(v, nan=-1.).clamp(-1e10, 1e10))
            v = ((v - mu) / sd).clamp(-5, 5).T
            out[start:start + len(v)].copy_(v)
        return out
    return prep(x, 'cpu' if host else device), prep(z, device)


class Dense(nn.Module):

    def __init__(self, n, out, drop=.18, mid=384):
        super().__init__()
        layers = []
        for width in [mid, mid, mid // 2, mid // 4]:
            layers.extend([nn.Linear(n, width, bias=False), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop)])
            n = width
        layers.append(nn.Linear(n, out))
        self.stack = nn.Sequential(*layers)

    def forward(self, x):
        return self.stack(x)


def train(x, y, z, wt=None, kind='rank', objective='binary', epochs=10, lr=.002, drop=.22, bs=4096, rs=0,
    monitor=None, mid=384, repeat=1, quantiles=None):
    """Return the ensemble mean, using a fixed (validation-selected) schedule."""
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(seed + rs)
    # The encoded large retail panel can also be streamed from host RAM
    # without changing its values or the seeded order of mini-batches.
    host = 2 * x.size > torch.cuda.mem_get_info()[0] * .42
    features, infer = encode(x, z, kind, host=host)
    target = torch.as_tensor(y, dtype=torch.float32, device='cuda').reshape(len(x), -1)
    if wt is None:
        weight = torch.ones(len(x), 1, device='cuda')
    else:
        weight = torch.as_tensor(np.asarray(wt), dtype=torch.float32, device='cuda').view(-1, 1)
        weight = weight / weight.mean()
    if objective == 'quantile':
        grid = torch.as_tensor(quantiles, dtype=torch.float32, device='cuda').view(1, -1)
        def loss(u, v):
            return torch.maximum(grid * (v - u), (1 - grid) * (u - v))
    elif objective == 'binary':
        def loss(u, v):
            return F.binary_cross_entropy_with_logits(u, v, reduction='none')
    elif objective == 'mae':
        def loss(u, v):
            return torch.abs(v - u)
    else:
        raise ValueError(objective)
    log('NN', x.shape, kind, objective)

    def predict(model):
        model.eval()
        pred = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(infer), 16384):
                v = model(infer[i:i + 16384]).float()
                if objective == 'binary':
                    v = v.sigmoid()
                pred.append(v)
        result = torch.cat(pred).cpu().numpy()
        return result if objective == 'quantile' else result[:, 0]
    preds = []
    for r in range(repeat):
        torch.manual_seed(seed + rs + r)
        model = Dense(x.shape[1], 1 if objective != 'quantile' else len(quantiles), mid=mid, drop=drop).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.02, fused=True)
        num = len(x) // bs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=num,
            pct_start=.1, div_factor=8, final_div_factor=10)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(x), device='cuda')
            for j in range(num):
                i = perm[j * bs:(j + 1) * bs]
                opt.zero_grad(set_to_none=True)
                inputs = features.index_select(0, i.cpu()).cuda() if host else features[i]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model(inputs).float()
                l = (loss(out, target[i]) * weight[i]).mean()
                l.backward()
                opt.step()
                sch.step()
            if monitor and VALID and r == 0 and (ep == 0 or ep % 2 == 1):
                monitor(kind + ':' + str(ep + 1), predict(model))
        preds.append(predict(model))
        del model, opt, sch
    del features, infer, target, weight
    torch.cuda.empty_cache()
    return np.mean(preds, axis=0)
