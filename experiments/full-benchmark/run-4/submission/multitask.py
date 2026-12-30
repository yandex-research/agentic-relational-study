"""Joint training on clicks, impressions, visit and search volume thresholds.
Non-overlapping and overlapping date samples; each task only supervises
its outputs where that label is defined."""

import numpy as np
import torch
import torch.nn.functional as F
from tensor import encode, fit


def paired(x, z, extra):
    days = x.history.values
    y = extra
    click, visit, ns, im, ds, sv = [y[k].to_numpy() for k in ["click", "visit", "ns", "imp", "ds", "sv"]]
    active = np.isfinite(click)
    seen = np.isfinite(visit)
    click = np.nan_to_num(click)
    visit = np.nan_to_num(visit)
    l = []
    w = []

    def add(target, wt):
        l.append(np.nan_to_num(target).astype("f"))
        w.append(np.broadcast_to(wt, len(click)).astype("f"))

    add(click > 1, active * 2)
    add(visit > 1, seen)
    add(click > 0, active * 1.25)
    add(click > 2, active * 0.8)
    for i in [3, 6, 12, 25, 60]:
        add(visit > i, seen * 0.24)
    for i in [1, 3, 7, 15, 30, 60]:
        add(ns > i, active * 0.23)
    for i in [0, 4, 10, 20, 50]:
        add(im > i, active * 0.23)
    add(ds > 1, active * 0.3)
    add(sv > 1, seen * 0.3)
    add(sv > 3, seen * 0.25)
    add(active, 0.20)
    add(seen, 0.20)
    l = np.stack(l, 1)
    w = np.stack(w, 1)
    n = l.shape[1]
    tgt = np.concatenate([l, w], 1)
    a = x.drop(columns=["click", "visit"])
    pn = []
    for i in range(10):
        mask = days > 0 if i % 2 == 0 else (days.max() - days) % 4 == (i // 2) % 4
        xx, zz = encode(a.iloc[mask], z, seed=220 + i, mode=["rank", "both", "rank", "rank"][i % 4])

        def loss(p, y):
            return F.binary_cross_entropy_with_logits(p, y[:, :n], weight=y[:, n:])

        pp = fit(
            xx,
            tgt[mask],
            zz,
            loss,
            nout=n,
            epochs=15 if i % 2 else 8,
            dims=(384, 192, 128),
            drop=0.41,
            batch=2048,
            seed=828 + i,
            peak=0.0035,
            pdrop=0.13,
            select=[3, 6] if i % 2 == 0 else [5, 9],
        )
        del xx, zz
        torch.cuda.empty_cache()
        pm = np.average(pp, axis=0, weights=[0.15, 0.32, 0.53])
        pn.append(pm)
    torch.cuda.empty_cache()
    return np.mean(pn, 0)
