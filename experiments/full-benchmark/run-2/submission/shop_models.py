"""Retail learners: mix boosting with ordinal/robust neural estimates.

The index constants below refer to the layout produced by history.cpp;
user inputs have 10 (books) or 13 (fashion) static fields, item inputs
25 or 22 respectively. Monetary totals in the fashion history are in
milli-units to retain resolution in float32.
"""

import gc

import numpy as np
from core import cat, lgb, log
from retail import load
from shop_nn import nn_predict


def mlp(kind, x, y, z, w, ensemble=4):
    import torch

    out = nn_predict(kind, x, y, z, w, ensemble=ensemble, epochs=12 if len(x) < 2400000 else 9)
    gc.collect()
    torch.cuda.empty_cache()
    return out


def churn(d, paths, k):
    x, y, z, a = load(paths, k)
    w = np.exp(-a / (1000 if d.name == "amazon" else 500))
    w /= w.mean()
    preds = []
    for i, depth in enumerate([7, 8]):
        preds.append(
            cat(
                x,
                y,
                z,
                lr=0.08,
                depth=depth,
                n=460 if i == 0 else 360,
                weight=w,
                gpu=True,
                seed=i + 7,
                gpu_ram_part=0.55,
            )
        )
    boost = np.mean(preds, axis=0)
    log(k, "boosted")
    neural = mlp(k, x, y, z, w)
    d.save(k, 0.44 * boost + 0.56 * neural)


def train_hm(d, paths):
    k = "item-sales"
    x, y, z, a = load(paths, k)
    w = np.exp(-a / 500)
    w /= w.mean()
    # Model relative growth, to share information between SKUs of
    # different popularity. Moderate weighting towards high-volume SKUs.
    scale = 0.12 + x[:, 73] * 0.001
    zscale = 0.12 + z[:, 73] * 0.001
    weight = w * np.minimum(scale, 5) ** 0.55
    p = lgb(
        x,
        np.log((y + 0.03) / scale),
        z,
        loss="regression_l1",
        n=220,
        leaves=48,
        lr=0.065,
        weight=weight / weight.mean(),
        max_bin=127,
        min_data_in_leaf=250,
    )
    p = np.maximum(0, np.exp(p) * zscale - 0.03)
    log("fit sales trend")
    q = mlp(k, x, y, z, w, ensemble=3)
    # Reduced model with explicit within-SKU volume and channel ratios
    # instead of the large cross-section of peer & calendar features.
    from momentum import ratios

    xv = np.column_stack([x[:, :369], ratios(x)])
    zv = np.column_stack([z[:, :369], ratios(z)])
    r = mlp(k, xv, y, zv, w, ensemble=3)
    del xv, zv
    pred = 0.5 * p + 0.27 * 0.86 * q + 0.23 * 0.96 * r
    # Products with no observed demand for weeks have zero median sales
    pred[(pred < 0.009) | (z[:, 23] < 0) | (z[:, 24] > 35)] = 0
    d.save(k, pred)
    del x, z
    gc.collect()
    churn(d, paths, "user-churn")


def train_az(d, paths):
    for k in ["item-ltv", "user-ltv"]:
        x, y, z, a = load(paths, k)
        w = np.exp(-a / 1000)
        w /= w.mean()
        if k == "item-ltv":
            # Unit count times a known book price; the conditional median
            # of the strictly positive count is itself an integer.
            units = np.maximum(1, np.rint(y / np.maximum(x[:, 5], 0.01)))
            full = mlp(k, x, units, z, w, ensemble=5)
            # No calendar or peer totals in this second view (-76 = the
            # final 4*17 group statistics and 8 calendar covariates). This
            # limits extrapolation of growth seen in the older periods.
            local = mlp(k, x[:, :-76], units, z[:, :-76], w, ensemble=5)
            q = 0.94 * full**0.6 * local**0.4
            # For releases use a model of author popularity and the launch
            # trajectories of other books in the same catalogue.
            from catalogue import estimate

            mask, cold = estimate(d)
            q[mask] = cold**0.85 * full[mask].clip(1) ** 0.15
            pred = np.rint(q).clip(1) * z[:, 5]
        else:
            q = mlp(k, x, y, z, w, ensemble=5)
            pred = np.where(q > 1.8, q, 0)
        d.save(k, pred)
        del x, z
        gc.collect()
    for k in ["item-churn", "user-churn"]:
        churn(d, paths, k)
