"""Distributional MLP. Quantile inputs fit on a fixed training subsample.
For monetary tasks jointly estimate a robust location and many points of
an exceedance-probability curve. Use both heads for the conditional median.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from core import REG, log


def prep(x, z):
    n, m = x.shape
    sample = x[np.random.default_rng(23).choice(n, min(n, 40000), replace=False)]
    samp = torch.tensor(sample, device="cuda")
    lo = torch.quantile(samp, 0.001, dim=0)
    hi = torch.quantile(samp, 0.999, dim=0)
    q = torch.quantile(
        samp, torch.linspace(0.0005, 0.9995, 192, device="cuda"), dim=0
    ).T.contiguous()
    keep = samp.amax(0) > samp.amin(0)
    q = q[keep]
    lo = lo[keep]
    hi = hi[keep]
    mean = samp[:, keep].clamp(lo, hi).mean(0)
    sd = samp[:, keep].clamp(lo, hi).std(0).clamp(min=1e-4)
    keep = torch.where(keep)[0]

    def apply(a):
        ret = torch.empty((len(a), len(keep)), device="cuda", dtype=torch.float32)
        for start in range(0, len(a), 65536):
            end = min(start + 65536, len(a))
            v = torch.as_tensor(a[start:end], device="cuda")[:, keep]
            trans = v.T.contiguous()
            b = torch.searchsorted(q, trans, out_int32=True, right=False) + torch.searchsorted(
                q, trans, out_int32=True, right=True
            )
            r = torch.erfinv((b.T.float() / 192.0 - 1).clamp(-0.998, 0.998)) * 1.41421
            ret[start:end] = 0.8 * r + 0.2 * ((v - mean) / sd).clamp(-4, 4)
        return ret

    return apply(x), apply(z)


def fix_scale(kind, x):
    if kind == "item-sales":
        # Revenue from the past week and extrapolated past three days
        return 0.03 + 0.001 * (0.72 * x[:, 73] + 0.28 * x[:, 49] * 7 / 3)
    if kind == "user-ltv":
        return np.full(len(x), 10.0, dtype=np.float32)
    if kind == "item-ltv":
        return 0.6 * x[:, 72] + 0.4 * x[:, 56] * 3 + 1.5
    return np.ones(len(x), np.float32)


def nn_predict(kind, x, y, z, weights, ensemble=3, epochs=11):
    torch.manual_seed(403)
    torch.set_float32_matmul_precision("high")
    reg = kind in REG
    # y is raw sales or monetary value, except for item-ltv (units).
    if reg:
        scale = fix_scale(kind, x)
        dst = fix_scale(kind, z)
        shift = {"item-sales": 0.03, "item-ltv": 0.5, "user-ltv": 10.0}[kind]
        if kind == "user-ltv":
            bins = np.linspace(0, 4.6, 64, dtype=np.float32)
            aux = y > 0
            weights = weights * (1 + x[:, 69].clip(0, 500) / 60) ** 0.36
        else:
            bins = np.linspace(-2.2, 2.2, 65, dtype=np.float32)
            aux = y > (1.1 if kind == "item-ltv" else 0)
            weights = weights * scale.clip(0.03, 250) ** (0.31 if kind == "item-ltv" else 0.58)
        y = np.log((y + shift) / scale).clip(-7, 7)
        targets = np.column_stack([y, aux]).astype(np.float32)
        bins = torch.tensor(bins, device="cuda")
    xx, zz = prep(x, z)
    yy = torch.tensor(targets if reg else y, dtype=torch.float32, device="cuda")
    ww = torch.tensor(weights / weights.mean(), dtype=torch.float32, device="cuda")
    log("MLP", kind, xx.shape)

    def decode(h):
        if not reg:
            return torch.sigmoid(h[:, 0])
        quant = h[:, 0]
        d = (bins[-1] - bins[0]) / (len(bins) - 1)
        ordinal = bins[0] + (torch.sigmoid(h[:, 2:] * 14).sum(1) - 0.5) * d
        if kind == "user-ltv":
            ordinal = ordinal.clamp(min=0)
            out = 0.3 * quant + 0.7 * ordinal
            out = torch.where(h[:, 1] < -0.1, torch.zeros_like(out), out)
        else:
            out = 0.6 * quant + 0.4 * ordinal
        return out

    preds = []
    for i in range(ensemble):
        layers = []
        prev = xx.shape[1]
        for j, h in enumerate(([384, 256, 128], [512, 256, 128], [384, 384, 192, 128])[i % 3]):
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.SiLU(),
                    nn.Dropout([0.18, 0.25, 0.2][i % 3]),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, len(bins) + 2 if reg else 1))
        model = nn.Sequential(*layers).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.025, fused=True)
        for ep in range(epochs):
            opt.param_groups[0]["lr"] = 0.0035 * (
                0.1 + 0.9 * np.cos(ep * np.pi * 0.5 / epochs) ** 2
            )
            model.train()
            for ix in torch.randperm(len(x), device="cuda").split(4096):
                if len(ix) < 2:
                    continue
                f = model(xx[ix])
                truth = yy[ix]
                if reg:
                    direct = F.smooth_l1_loss(
                        f[:, 0], truth[:, 0], reduction="none", beta=0.1 if ep < 4 else 0.035
                    )
                    hit = F.binary_cross_entropy_with_logits(f[:, 1], truth[:, 1], reduction="none")
                    cls = (truth[:, 0:1] > bins).float()
                    curve = F.binary_cross_entropy_with_logits(
                        f[:, 2:], cls, reduction="none"
                    ).mean(1)
                    loss = direct + 0.35 * hit + 2.0 * curve
                else:
                    loss = F.binary_cross_entropy_with_logits(f[:, 0], truth, reduction="none")
                loss = (loss * ww[ix]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep in [epochs // 2, epochs * 3 // 4, epochs - 2, epochs - 1]:
                model.eval()
                with torch.no_grad():
                    preds.append(
                        torch.cat([decode(model(t)) for t in zz.split(16384)]).cpu().numpy()
                    )
        log("MLP member", i)
    v = np.mean(preds, axis=0)
    if reg:
        v = np.maximum(0, np.exp(np.clip(v, -5, 6)) * dst - shift)
    return v
