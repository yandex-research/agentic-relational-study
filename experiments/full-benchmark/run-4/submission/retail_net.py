import numpy as np
import torch
import torch.nn.functional as F
from common import DEV
from scipy.special import expit
from tensor import binary, encode, fit


def sales_nn(db, x, y, z, names, days, ev, num=4):
    def get(x, k):
        return x[:, names.index(k)]

    px = get(x, "pbase").clip(4)
    pz = get(z, "pbase").clip(4)
    bx = np.log(0.60 + get(x, "adj"))
    bz = np.log(0.60 + get(z, "adj"))
    ly = np.log(y / px + 0.60)
    binary = (y > 0).astype("f")
    weight = ((px / 130) ** 0.34 * np.exp(bx * 0.26)).clip(0.25, 5) * np.minimum(1, 1.3 - days / 490)
    weight /= weight.mean()

    def loss(p, label):
        y, w, has, off = label.unbind(dim=1)
        reg = p[:, 0] - y
        err = p[:, 1] - y
        pr = F.binary_cross_entropy_with_logits(p[:, 2] + 1.7 * off - 0.75, has, reduction="none")
        s = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.1, reduction="none")
        return (w * (reg**2 + 0.73 * s + 0.3 * pr)).mean()

    results = []
    for i in range(num):
        # One model without global calendar and cohort shifts
        cols = [
            j
            for j, k in enumerate(names)
            if i % 2 == 0
            or not (k.startswith(("grp_", "pay", "prodage")))
            or (k.startswith(("grp_style", "grp_brand")))
        ]

        def inputs(a):
            return a if len(cols) == a.shape[1] else np.asfortranarray(a.T[cols].T)

        a, b = encode(inputs(x), inputs(z), seed=i, mode="rank" if i % 3 == 2 else "both")
        lab = np.stack([ly - bx, weight ** (0.65 if i % 2 else 1), binary, bx], 1)

        def decode(p):
            mu = (np.exp(p[:, 0] + bz) - 0.6).clip(0)
            med = (np.exp(p[:, 1] + bz) - 0.6).clip(0)
            nz = expit(p[:, 2] + 1.7 * bz - 0.75)
            mix = 0.6 * mu + 0.4 * med
            amount = np.where(nz < 0.5, 0, np.maximum(mix, 0.65)) * pz
            return mu * pz, med * pz, nz, amount

        def cb(p, e):
            ev(decode(p)[3], f"net{i}-{e}")

        ps = fit(
            a,
            lab,
            b,
            loss,
            3,
            epochs=10,
            dims=(512, 384, 192),
            drop=0.25,
            batch=6144,
            seed=550 + i,
            peak=0.003,
            pdrop=0.008,
            select=[4, 6, 8],
            callback=cb,
        )
        pred = np.average(ps, 0, weights=[0.08, 0.22, 0.33, 0.37])
        results.append(pred)
        if DEV:
            np.save(db.cache / f"salesmlp{i}.npy", pred)
        del a, b
        torch.cuda.empty_cache()
    agg = np.mean(results, axis=0)
    p = decode(agg)
    for a, k in zip(p, ["mu", "median", "nonzero", "mix"]):
        if k != "nonzero":
            ev(a, k)
    return p


def customer_nn(db, x, y, z, names, days, ev, num=3):
    w = np.exp(-days / 250)
    w /= w.mean()
    p = binary(x, y, z, weights=w, epochs=7, nmodels=num, callback=ev, batch=6144, peak=0.003, drop=0.32)
    ev(p, "nn")
    return p
