"""GPU dense and ordinal models. The input mapping is learned solely from
the training fold. Prediction uses frozen batch norm and no query statistics."""

import numpy as np
import torch
import torch.nn.functional as F
from common import SEED, as_float
from scipy.special import expit
from torch import nn


def clean(x):
    if isinstance(x, np.ndarray) and not x.flags.writeable:
        x = x.copy()
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def encode(x, z, seed=0, mode="both"):
    # quantile-normal and log-scale representations
    rng = np.random.default_rng(seed + SEED)
    x = as_float(x)
    z = as_float(z)
    idx = rng.choice(len(x), min(len(x), 52000), replace=False)
    sample = clean(x[idx]).contiguous()
    num = 256
    split = (
        torch.nanquantile(sample, torch.linspace(0.0005, 0.9995, num, device="cuda"), dim=0)
        .nan_to_num()
        .T.contiguous()
    )
    lookup = torch.erfinv((torch.arange(2 * num + 1, device="cuda").float() / num - 1) * 0.997) * 1.414214

    def rawrank(v):
        a = v.T.contiguous()
        r1 = torch.searchsorted(split, a, out_int32=True, right=False)
        r2 = torch.searchsorted(split, a, out_int32=True, right=True)
        return torch.where(torch.isnan(a), -2.7, lookup[r1 + r2]).T.contiguous()

    def rawlog(v):
        return (v.sign() * v.abs().log1p()).nan_to_num()

    def fit(vals):
        return torch.std_mean(vals, dim=0)

    sd, mu = fit(rawrank(sample))
    s2, m2 = fit(rawlog(sample))
    n = x.shape[1]
    width = n * (2 if mode == "both" else 1)
    valid = []
    if mode != "log":
        valid.append(sd > 0.001)
    if mode != "rank":
        valid.append(s2 > 1.0e-6)
    mask = torch.where(torch.cat(valid))[0]
    width = len(mask)

    def calc(a):
        out = torch.empty((len(a), width), device="cuda", dtype=torch.float16)
        for start in range(0, len(a), 80000):
            v = clean(a[start : start + 80000]).contiguous()
            parts = []
            if mode != "log":
                parts.append(((rawrank(v) - mu) / sd.clamp(min=0.24)).clamp(-5, 5))
            if mode != "rank":
                parts.append(((rawlog(v) - m2) / s2.clamp(min=0.05)).clamp(-5, 5))
            out[start : start + len(v)] = torch.cat(parts, dim=1)[:, mask]
        return out

    return calc(x), calc(z)


class Net(nn.Module):
    def __init__(self, n, out, dims, drop, pdrop=0.0, head=None):
        super().__init__()
        l = [nn.Dropout(pdrop)]
        for d in dims:
            l.extend(
                [nn.Linear(n, d, bias=False), nn.BatchNorm1d(d, momentum=0.03), nn.SiLU(), nn.Dropout(drop)]
            )
            n = d
        self.body = nn.Sequential(*l)
        self.top = nn.Linear(n, out) if head is None else head

    def forward(self, x):
        return self.top(self.body(x)).float()


@torch.inference_mode()
def infer(net, z, batch=32768):
    net.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([net(Z.float()) for Z in z.split(batch)]).float().cpu().numpy()


def fit(
    x,
    y,
    z,
    loss,
    nout=1,
    epochs=10,
    dims=(512, 320, 192),
    drop=0.25,
    batch=4096,
    seed=0,
    peak=0.003,
    pdrop=0.012,
    callback=None,
    select=(),
    head=None,
):
    torch.manual_seed(seed + SEED)
    m = Net(x.shape[1], nout, dims, drop, pdrop, head).to("cuda")
    y = clean(y)
    steps = len(x) // batch
    n = steps * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=peak, weight_decay=0.012, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, peak, total_steps=n, pct_start=0.1, div_factor=8.0, final_div_factor=4.0, cycle_momentum=False
    )
    preds = []
    select = set(select) | {epochs}
    for i in range(epochs):
        m.train()
        ix = torch.randperm(len(x), device="cuda")[: steps * batch].view(steps, batch)
        for idx in ix.unbind():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(x[idx].float())
            l = loss(p, y[idx])
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, foreach=True)
            opt.step()
            sched.step()
        if i + 1 in select:
            pred = infer(m, z)
            preds.append(pred)
            if callback is not None:
                callback(pred, i + 1)
    return preds


def binary(
    x,
    y,
    z,
    weights=None,
    epochs=8,
    nmodels=3,
    callback=None,
    batch=4096,
    peak=0.002,
    drop=0.28,
    dims=(512, 256, 128),
    first_seed=0,
):
    label = np.stack([y, np.ones(len(y)) if weights is None else weights], 1)

    def loss(p, y):
        return F.binary_cross_entropy_with_logits(p[:, 0], y[:, 0], weight=y[:, 1])

    pp = []
    for i in range(nmodels):
        a, b = encode(x, z, seed=i, mode="both" if i % 2 == 0 else "rank")

        def ev(p, ep):
            if callback:
                callback(expit(p[:, 0]), str(i) + "_" + str(ep))

        out = fit(
            a,
            label,
            b,
            loss,
            epochs=epochs,
            batch=batch,
            dims=dims,
            drop=drop,
            seed=first_seed + 10 + i,
            peak=peak,
            select=[int(epochs * 0.6), epochs - 1],
            callback=ev,
        )
        pp.append((0.17 * out[0] + 0.33 * out[-2] + 0.5 * out[-1])[:, 0])
        del a, b
        torch.cuda.empty_cache()
    return expit(np.mean(pp, 0))


def ccdf_percentile(logits, bins, prob):
    # logits of the conditional survival curve; invert by interpolation
    x = np.asarray(bins)
    p = expit(logits)
    z = np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]
    q = np.asarray(prob)
    ix = ((z > q[:, None]).sum(1) - 1).clip(0, len(x) - 2)
    rows = np.arange(len(ix))
    frac = ((z[rows, ix] - q) / np.maximum(z[rows, ix] - z[rows, ix + 1], 0.0001)).clip(0, 1)
    return np.expm1(np.log1p(x[ix]) * (1 - frac) + np.log1p(x[ix + 1]) * frac)
