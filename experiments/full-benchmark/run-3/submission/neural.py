"""Distributional MLP. All transforms (including CDFs) learned on the training block."""

import numpy as np
import torch
import torch.nn.functional as F
from common import SEED, log
from torch import nn


def preprocess(x, q, device="cuda", sample=50000):
    n, p = x.shape
    sample = min(sample, n)
    ind = np.random.default_rng(SEED).choice(n, sample, replace=False)
    x = np.asarray(x, dtype="float32")
    q = np.asarray(q, dtype="float32")
    a = torch.tensor(x[ind].T.copy(), device=device).nan_to_num(nan=-1e30)
    a = torch.sort(a, dim=1).values
    # use a fixed resolution, with midrank transform for repeated values
    a = a[:, torch.linspace(0, sample - 1, min(2048, sample), device=device).long()].contiguous()

    def apply(x):
        dst = torch.empty((len(x), p), device=device, dtype=torch.float16)
        for i in range(0, len(x), 65536):
            v = torch.as_tensor(np.ascontiguousarray(x[i : i + 65536].T), device=device).nan_to_num(
                nan=-1e30
            )
            r = torch.searchsorted(a, v, right=True, out_int32=True) + torch.searchsorted(
                a, v, right=False, out_int32=True
            )
            tr = (r.float() / a.shape[1] - 1).clamp_(-0.997, 0.997).erfinv_() * 1.414214
            dst[i : i + 65536] = tr.T
        return dst

    X = apply(x)
    Q = apply(q)
    return X, Q


class MLP(nn.Module):
    def __init__(self, d, outputs, width=384, layers=3, drop=0.20):
        super().__init__()
        seq = []
        for l in range(layers):
            seq.extend(
                [
                    nn.Linear(d if l == 0 else width, width),
                    nn.BatchNorm1d(width),
                    nn.SiLU(),
                    nn.Dropout(drop),
                ]
            )
        self.body = nn.Sequential(*seq, nn.Linear(width, outputs))

    def forward(self, x):
        return self.body(x)


def net(
    x,
    q,
    y,
    epochs=10,
    lr=0.003,
    batch=8192,
    seed=0,
    wt=None,
    loss="binary",
    nmodels=1,
    annual=None,
    **kwargs,
):
    """y is [n, k] for logit tasks, [n,1] otherwise. Returns predictions averaged over seeds."""
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    X, Q = preprocess(x, q, device)
    Y = torch.as_tensor(np.asarray(y).reshape(len(x), -1), device=device, dtype=torch.float32)
    if wt is not None:
        W = torch.as_tensor(np.asarray(wt).reshape(len(x), -1), device=device, dtype=torch.float32)
        W = W / W.mean()
    log("network:", X.shape, Q.shape, Y.shape)
    pred = []
    for i in range(nmodels):
        torch.manual_seed(seed + i + SEED)
        model = MLP(X.shape[1], Y.shape[1], **kwargs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, fused=True)
        steps = len(X) // batch
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            lr,
            epochs=epochs,
            steps_per_epoch=steps,
            pct_start=0.1,
            div_factor=8.0,
            final_div_factor=4.0,
        )
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(X), device=device)
            for k in range(steps):
                j = perm[k * batch : k * batch + batch]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(X[j].float())
                    if loss == "binary":
                        ls = F.binary_cross_entropy_with_logits(out, Y[j], reduction="none")
                    elif loss == "mae":
                        ls = (out - Y[j]).abs()
                    elif loss == "smooth":
                        ls = F.smooth_l1_loss(out, Y[j], reduction="none", beta=0.1)
                    else:
                        ls = (out - Y[j]) ** 2
                    if wt is not None:
                        ls = ls * W[j]
                    ls = ls.mean()
                ls.backward()
                opt.step()
                sched.step()
            if ep == epochs - 1 or annual is not None:
                model.eval()
                with torch.no_grad():
                    v = torch.cat(
                        [
                            model(F.pad(z.float(), (0, 0, 0, batch - len(z))))[: len(z)]
                            for z in Q.split(batch)
                        ],
                        0,
                    )
                    v = (torch.sigmoid(v) if loss == "binary" else v).cpu().numpy()
                if annual is not None:
                    annual(ep, v)
        pred.append(v)
        del model, opt
    return np.mean(pred, axis=0)


def interpolate(p, thresholds):
    """Find the median given a sample of the survival curve."""
    v = np.minimum.accumulate(np.clip(p, 0, 1), axis=1)
    v = np.column_stack([np.ones(len(v)), v, np.zeros(len(v))])
    t = np.r_[thresholds[0], thresholds, thresholds[-1]]
    lo = (v > 0.5).sum(axis=1) - 1
    rows = np.arange(len(lo))
    ph = v[rows, lo]
    pl = v[rows, lo + 1]
    return t[lo] + (t[lo + 1] - t[lo]) * ((ph - 0.5) / (ph - pl))
