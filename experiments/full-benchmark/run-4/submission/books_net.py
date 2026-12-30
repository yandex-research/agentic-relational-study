"""Distributional MLP for customer spend and non-return probability."""

import numpy as np
import torch
import torch.nn.functional as F
from common import DEV, VAL, log, score
from scipy.special import expit, logit
from tensor import ccdf_percentile, clean, encode, fit


def user_net(db, x, y, v, z, names, day, ids, prob, models=3):
    import amazon

    tc = "user-churn"
    tv = "user-ltv"
    c = db.y(tc)
    t = db.y(tv)
    ii = amazon.align(db, tc, ids)
    jj = amazon.align(db, tv, ids)
    bins = np.array(
        [
            0.01,
            2.5,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            22,
            25,
            28,
            30,
            32,
            35,
            38,
            41,
            45,
            50,
            55,
            60,
            65,
            70,
            80,
            90,
            100,
            115,
            130,
            150,
            175,
            200,
            235,
            275,
            325,
            400,
            500,
            630,
            800,
            1000,
            1300,
            1700,
            2200,
            3000,
            5000,
        ]
    )

    def baseline(a):
        def f(k):
            return a[:, names.index(k)]

        return np.log(9 + 0.52 * f("amt91") + 0.20 * (f("amt182") - f("amt91")) + 0.28 * f("amt365") * 0.25)

    bx, bz = baseline(x), baseline(z)
    active = (v > 0).astype("f")
    lb = clean(bins).log()

    def loss(p, label):
        y, act, lv, b, w = label.unbind(1)
        m = p[:, 1] + b
        s = (p[:, 2] - 0.7).sigmoid() + 0.15
        logits = (m[:, None] - lb) / s[:, None] + p[:, 3:]
        ordinal = F.binary_cross_entropy_with_logits(
            logits, (lv[:, None] > lb).float(), reduction="none"
        ).mean(1)
        pa = F.binary_cross_entropy_with_logits(p[:, 0], y, reduction="none")
        err = F.smooth_l1_loss(m, lv, beta=0.6, reduction="none")
        return ((pa + act * (3 * ordinal + 0.25 * err)) * w).mean()

    def extract(p):
        m = bz + p[:, 1]
        s = expit(p[:, 2] - 0.7) + 0.15
        return p[:, 0], (m[:, None] - np.log(bins)) / s[:, None] + p[:, 3:]

    def measure(p, name):
        if not VAL:
            return
        l, cond = extract(p)
        pr = expit(l)
        score(tc, c, pr[ii], name)
        ans = ccdf_percentile(cond, bins, 0.5 / (1 - pr).clip(0.05))
        ans[pr >= 0.5] = 0
        score(tv, t, ans[jj], name)

    logits = []
    conds = []
    for i in range(models):
        a, b = encode(x, z, seed=12 + i, mode=["both", "rank", "both", "log"][i % 4])
        log("encoded", a.shape)
        w = np.exp(-day / [1050, 760, 1900, 680][i % 4])
        w = w / w.mean()
        label = np.stack([(y == 0), active, np.log(np.maximum(0.001, v)), bx, w], 1)

        def ev(p, ep):
            measure(p, "net" + str(i) + "_" + str(ep))

        ps = fit(
            a,
            label,
            b,
            loss,
            nout=3 + len(bins),
            epochs=9,
            dims=(512, 384, 192),
            drop=0.25,
            batch=6144,
            seed=31 + i,
            peak=0.0032,
            pdrop=0.012,
            callback=ev,
            select=[4, 6, 8],
        )
        p = np.average(ps, 0, weights=[0.05, 0.17, 0.31, 0.47])
        l, co = extract(p)
        logits.append(l)
        conds.append(co)
        if DEV:
            np.save(db.cache / f"bookMLP{i}.npy", p.astype("f"))
        del a, b
        torch.cuda.empty_cache()
    pr = expit(np.mean(logits, axis=0))
    cond = np.mean(conds, axis=0)
    mean = 0.48 * pr + 0.52 * prob
    if VAL:
        score(tc, c, mean[ii], "trees plus dense")
    # Conservative adjustment to the non-return logit in the conditional
    # median calculation only; the raw blend is used for classification.
    pp = expit(logit(mean) + 0.20)
    ans = ccdf_percentile(cond, bins, 0.5 / (1 - pp).clip(0.05))
    ans[pp >= 0.5] = 0
    return mean, ans


def item_net(db, meta, tree):
    import amazon

    k = "item"
    names = meta[k]
    x = []
    num = []
    active = []
    days = []
    for off in meta["dates"]:
        a = np.load(db.cache / f"{k}{off}.npy", mmap_mode="r")
        b = np.load(db.cache / f"{k}{off}.npz")
        if not off:
            z = a
            ids = b["id"]
            break
        x.append(a)
        num.append(b["num"])
        active.append(b["active"])
        days.append(np.full(len(a), off, "f"))
    x = np.concatenate(x)
    num = np.concatenate(num)
    active = np.concatenate(active)
    days = np.concatenate(days)
    tc = "item-churn"
    tv = "item-ltv"
    c = db.y(tc)
    t = db.y(tv)
    ii = amazon.align(db, tc, ids)
    jj = amazon.align(db, tv, ids)
    price = z[:, names.index("price")]
    price_x = x[:, names.index("price")]

    def baseline(a):
        def f(k):
            return a[:, names.index(k)]

        return np.log(0.8 + 0.41 * f("wavg") + 0.32 * f("n91") + 0.14 * f("q3") + 0.13 * f("q1"))

    rate = np.array([meta["market"].get(str(j * 91), [0])[0] for j in range(len(meta["dates"]))], dtype="f")[
        (days / 91).astype(int)
    ]
    bx, bz = baseline(x), baseline(z)
    bins = np.array(
        [
            1.5,
            2.5,
            3.5,
            4.5,
            5.5,
            6.5,
            7.5,
            8.5,
            10.5,
            13.5,
            17.5,
            22.5,
            28.5,
            36.5,
            45.5,
            57.5,
            72.5,
            90.5,
            115.5,
            150.5,
            200.5,
            270.5,
            360.5,
            470.5,
            640.5,
            850.5,
            1150.5,
            1600.5,
            2350.5,
        ]
    )
    lb = clean(bins).log()
    log("item neural", x.shape, z.shape)

    def loss(p, label):
        y, act, lv, b, w, scale = label.unbind(1)
        m = p[:, 1] + b
        s = (p[:, 2] - 0.7).sigmoid() + 0.09
        logits = (m[:, None] - lb) / s[:, None] + p[:, 4:]
        ordinal = F.binary_cross_entropy_with_logits(
            logits, (lv[:, None] > lb).float(), reduction="none"
        ).mean(1)
        pa = F.binary_cross_entropy_with_logits(p[:, 0], y, reduction="none")
        err = 0.4 * (m - lv) ** 2 + 0.36 * F.smooth_l1_loss(p[:, 3] + b, lv, beta=0.07, reduction="none")
        return ((pa * act + (1 - y) * (2 * ordinal + err) * scale) * w).mean()

    def extract(p):
        m = bz + p[:, 1]
        s = expit(p[:, 2] - 0.7) + 0.09
        return p[:, 0], (m[:, None] - np.log(bins)) / s[:, None] + p[:, 4:], 0.55 * m + 0.45 * (p[:, 3] + bz)

    def decode(p):
        l, cond, mu = extract(p)
        pr = expit(l)
        q = ccdf_percentile(cond, bins, np.full(len(cond), 0.5))
        q = np.where(cond[:, 0] < 0, 1, q)
        return pr, np.exp(0.55 * mu + 0.45 * np.log(q.clip(1)))

    def measure(p, name):
        if not VAL:
            return
        pr, ans = decode(p)
        score(tc, c, pr[ii], name)
        score(tv, t, (price * np.round(ans).clip(1))[jj], name)

    pp = [[], []]
    for norm, i in [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3)]:
        a, b = encode(x, z, seed=12 + i, mode=["both", "rank", "both", "log"][i % 4])
        log("encoded", a.shape)
        w = np.exp(-days / [1100, 820, 1700, 640][i % 4])
        w = w / w.mean()
        scale = (1 + np.exp(bx * 0.24)) * (price_x.clip(6, 160) / 16) ** 0.37
        scale /= scale.mean()
        lv = np.log(np.maximum(1, num)) - norm * rate * (1 - 1 / np.maximum(1, num))
        label = np.stack([(num == 0), active, lv, bx, w, scale ** ([1.0, 0.15, 0.62, 0.9][i % 4])], 1)

        def ev(p, ep):
            measure(p, "net" + str(i + norm * 2) + "_" + str(ep))

        ps = fit(
            a,
            label,
            b,
            loss,
            nout=4 + len(bins),
            epochs=12,
            dims=(512, 384, 192),
            drop=0.25,
            batch=6144,
            seed=53 + i + norm * 42,
            peak=0.003,
            pdrop=0.008,
            callback=ev,
            select=[5, 8, 10],
        )
        p = np.average(ps, 0, weights=[0.05, 0.17, 0.31, 0.47])
        pp[norm].append(p)
        if DEV:
            np.save(db.cache / f"bookMLPitem{i + norm * 2}.npy", p.astype("f"))
        del a, b
        torch.cuda.empty_cache()
    p1, raw = decode(np.mean(pp[0], 0))
    p2, adj = decode(np.mean(pp[1], 0))
    return 0.17 * p1 + 0.33 * p2 + 0.50 * tree, raw, adj
