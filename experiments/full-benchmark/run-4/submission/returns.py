"""Capture history of repurchases, products' historical return propensity
and recurrence of day/channel/discount patterns. Databases only."""

import numpy as np
import pandas as pd
from common import log


def count(ix, n, v=None):
    return np.bincount(ix, v, minlength=n).astype("f")


def signals(user, art, t, b):
    n = len(user)
    d = t["d"].to_numpy()
    days = b["d"].to_numpy()
    u = t["u"].to_numpy()
    a = t["a"].to_numpy()
    shopper = b["u"].to_numpy()
    ch = t["on"].to_numpy()
    wei = b["channel"].to_numpy()
    pc = b["spend"].to_numpy()
    q = b["qty"].to_numpy()
    sale = b["sale"].to_numpy()
    gap = b["gap"].to_numpy()
    price = t["p"].to_numpy()
    ratio = t["rr"].to_numpy()
    ind = np.searchsorted(days * n + shopper.astype("int64"), d * n + u.astype("int64"))
    j = np.argsort(shopper, kind="stable")
    k = shopper[j]
    cum = np.empty_like(days)
    cum[j] = np.arange(len(j)) - np.repeat(
        np.where(np.r_[True, k[:-1] != k[1:]])[0], np.bincount(k)[np.unique(k)]
    )
    again = np.zeros_like(days, dtype="f")
    again[j[:-1]] = (k[:-1] == k[1:]) & (np.diff(days[j]) <= 7)
    stats = {}
    for key in ["a", "style", "kind", "dept", "indexg"]:
        val = art[key].to_numpy()[a].astype("int64")
        code = u.astype("int64") * (val.max() + 2) + val
        ix = np.argsort(code, kind="stable")
        eq = np.r_[False, np.diff(code[ix]) == 0]
        delta = np.empty(len(d), dtype=np.int16)
        delta[ix] = np.where(eq, np.r_[0, np.diff(d[ix])], -1)
        stats[key] = delta
    log("basket and item repeats")
    t0 = d.max()
    history = {}
    supply = {
        "a": a,
        "dept": art["dept"].to_numpy()[a],
        "kind": art["kind"].to_numpy()[a],
        "style": np.unique(art["style"].to_numpy(), return_inverse=True)[1][a],
    }
    supply["kindon"] = supply["kind"] * 2 + ch
    supply["rem"] = (np.round(price * 100).astype("i") % 1000) * 2 + ch
    for k, z in supply.items():
        zv = z - z.min()
        supply[k] = zv
        z = zv
        history[k] = np.zeros((4, int(z.max()) + 1), "f")
    s0 = 0
    for off in range(7 * ((t0 - 25) // 7), -1, -7):
        cutoff = t0 - off
        first, last = np.searchsorted(d, [cutoff - 7, cutoff], side="right")
        i0, i1 = np.searchsorted(days, [cutoff - 7, cutoff], side="right")
        h = slice(i0, i1)
        r = slice(first, last)
        ids, ix = np.unique(u[r], return_inverse=True)
        nn = len(ids)
        sz = count(ix, nn)
        z = {}

        def agg(name, v, sp=False):
            mu = count(ix, nn, v) / sz
            z[name] = mu
            if sp:
                hi = np.full(nn, -1e7, "f")
                lo = np.full(nn, 1e7, "f")
                np.maximum.at(hi, ix, v)
                np.minimum.at(lo, ix, v)
                z[name + "max"] = hi
                z[name + "min"] = lo

        # All purchases in [s0,first) have fully observed 7-day outcomes.
        for name, v in stats.items():
            delta = v[r]
            pos = delta >= 0
            recent = (delta <= 10) & (delta > 0)
            agg("repeat" + name, pos)
            agg("recent" + name, recent)
            agg("resp" + name, delta == 0)
            agg("dist" + name, np.where(delta < 0, 450, delta), True)
        back = slice(s0, first)
        s0 = first
        for key, zv in supply.items():
            mtx = history[key]
            z0 = zv[back]
            z1 = zv[r]
            l = mtx.shape[1]
            ret = again[ind[back]]
            prevbuy = cum[ind[back]]
            rr = prevbuy < 1
            for i, f in enumerate([None, ret, rr, rr * ret]):
                mtx[i] += count(z0, l, f)
            tau = 10 if key in ["a", "style"] else 50
            avg = (mtx[1] + tau * 0.2) / (mtx[0] + tau)
            cold = (mtx[3] + tau * 0.10) / (mtx[2] + tau)
            warm = (mtx[1] - mtx[3] + tau * 0.24) / (mtx[0] - mtx[2] + tau)
            agg(key + "_rate", avg[z1], True)
            agg(key + "_warm", warm[z1])
            agg(key + "_cold", cold[z1])
            agg(key + "_size", mtx[0, z1])
            agg(key + "_cf", (mtx[2, z1] + 2) / (mtx[0, z1] + 5))
        rem = np.round(price[r] * 100).astype("i") % 1000
        for remsize in [10, 100, 1000]:
            agg("rem" + str(remsize), rem % remsize, True)
            agg("fact" + str(remsize), rem % remsize == 0)
        for val in [1, 0.75, 0.9, 0.8, 0.85, 0.7, 0.5]:
            agg("frac" + str(val), abs(ratio[r] - val) < 0.005)
        agg("sized", q[ind[r]], True)
        agg("percent", price[r] / pc[ind[r]].clip(0.01), True)
        # Patterns over basket transitions. Indicators are assigned to the later basket.
        agos = cutoff - days[:i1]
        jj = np.flatnonzero(np.isin(shopper[:i1], ids) & (agos >= 7))
        u1 = shopper[jj]
        dd = agos[jj]
        targ = np.searchsorted(ids, u1)
        freq = count(targ, nn)
        den = freq.clip(1)
        ag = gap[jj]
        ti = days[jj]
        total = count(targ, nn, pc[jj])
        oc = count(targ, nn, wei[jj])
        cc = shopper[h]
        now = np.searchsorted(ids, cc)
        lst = np.zeros(nn, "i")
        lst[now] = np.arange(i0, i1)
        for name, signal in [
            ("all", np.ones_like(ag)),
            ("web", wei[jj] > 0.5),
            ("store", wei[jj] < 0.5),
            ("prom", sale[jj] > 0.35),
            ("short", ag <= 5),
            ("reg", abs(ag - 7) <= 1),
            ("multi", q[jj] >= 3),
            ("sale", sale[jj] > 0),
            ("large", pc[jj] > 500),
        ]:
            z["decay" + name] = count(targ, nn, signal * np.exp(-dd / 38))
            z["baskets" + name] = count(targ, nn, signal) / den
        for k in [3, 7, 10, 14, 21, 30, 45, 75, 120]:
            hist = ag <= k
            v = count(targ, nn, hist)
            z["gap" + str(k)] = v / den
            z["ngap" + str(k)] = v
        for name, v in [
            ("dow", (ti - days[lst][targ]) % 7 == 0),
            ("mon", abs((ti - days[lst][targ] + 15) % 30 - 15) < 4),
            ("channel", wei[jj] == wei[lst][targ]),
            ("size", q[jj] == q[lst][targ]),
            ("spend", abs(np.log((pc[jj] + 1) / (pc[lst][targ] + 1))) < 0.5),
            ("disc", sale[jj] == sale[lst][targ]),
        ]:
            z["same" + name] = count(targ, nn, v) / den
            z["sim" + name] = count(targ, nn, v * np.exp(-dd / 29))
        z["isregular"] = count(targ, nn, ag % 7 == 0) / den
        z["samechan"] = count(targ, nn, (ag <= 7) & (wei[jj] == wei[lst][targ])) / den
        z["spenddiff"] = pc[lst] - total / den
        z["ratioamt"] = pc[lst] / (1 + total / den)
        z["channelshift"] = abs(wei[lst] - oc / den)
        z["priceend"] = pc[lst] % 100
        z["spendlast"] = pc[lst] % 1
        z["coupons"] = pc[lst] % 25
        z["high"] = pc[lst] > 500
        yield off, pd.DataFrame(z, index=ids).astype("f")
