"""Additional two-hop collaborative features for the Books graph.

Customer keys form cohorts with characteristic catalog ranges. Compare a
reader's history with those of nearby readers on the *database* graph. The
population is always the full catalog/customer base; it does not depend on
queries, their ordering, or their split membership.
"""

import numpy as np
import pandas as pd


def count(e, n, v=None):
    return np.bincount(e, v, minlength=n).astype("f")


def mx(e, n, v):
    a = np.full(n, -np.inf, "f")
    np.maximum.at(a, e, v.astype("f", copy=False))
    a[a == -np.inf] = np.nan
    return a


def quantiles(lo, width, cuts):
    # vectorized percentile, ignoring users with no ratings yet
    n = (-len(lo)) % width
    arr = np.sort(np.pad(lo, (0, n), constant_values=np.nan).reshape(-1, width), 1)
    last = np.sum(np.isfinite(arr), 1) - 1
    j = np.arange(len(last))
    out = []
    for q in cuts:
        s = q * 0.01 * last
        a = np.floor(s).astype("i")
        b = np.ceil(s).astype("i")
        out.append((arr[j, a] * (1 - s + a) + arr[j, b] * (s - a)).astype("f"))
    return out


def features(g, t, us, ps):
    n, m = g.n
    s, e = np.searchsorted(g.d, [t - 91, t], side="right")
    p = g.p[:e]
    u = g.u[:e]
    d = g.d[:e]
    pn = count(p, n)
    un = count(u, m)
    last = mx(u, m, d)
    first = -mx(u, m, -d)
    up = count(u[s:], m)
    pp = count(p[s:], n)
    pi = p[s:]
    ui = u[s:]
    nd = np.nan_to_num(t - last, nan=-2)
    mat = {}
    prod = {}

    def peer(k, f, std=False):
        val = count(p, n, f[u])
        z = (val[pi] - f[ui]) / (pn[pi] - 1).clip(1)
        den = up[us].clip(1)
        prod["reader" + k] = val[ps] / pn[ps].clip(1)
        mat[k + "mu"] = count(ui, m, z)[us] / den
        if std:
            mat[k + "max"] = mx(ui, m, z)[us]

    def links(k, a, hi=False):
        prod[k] = a[ps]
        z = a[pi]
        mat[k + "mu"] = count(ui, m, z)[us] / up[us].clip(1)
        if hi:
            mat[k + "max"] = mx(ui, m, z)[us]

    peer("peerFreq", np.log1p(un), True)
    peer("peerRecent", np.log1p(up), True)
    peer("dormancy", np.log(1 + nd.clip(0)))
    peer("medium", ((un > 3) & (un < 11)).astype("f"))
    peer("active", ((up > 1) & (un > 3)).astype("f"))
    peer("sparse", (un < 3).astype("f"))
    peer("fresh", (t - first < 100).astype("f"))
    peer("readerage", np.nan_to_num(t - first, nan=0))
    peer("lifetime", np.nan_to_num(un / (t - first + 30), nan=0))
    for i, k in enumerate(
        ["name", "spaces", "num", "cap", "spec", "kindle", "anon", "reader", "full", "parent", "freqname"]
    ):
        if i not in (5, 6, 7, 8):
            continue
        val = g.df[1][:, i]
        peer("pc" + k, val)
    # Historical repeat readership past each title and author
    people = g.u[:s]
    keys = g.p[:s]
    obs = g.d[:s]
    near = t - obs < 455
    for key, k in [(keys, "book"), (g.df[0][keys, 3].astype("i"), "author")]:
        A = g.df[0][:, 3].astype("i") if k == "author" else np.arange(n)
        cnt = count(key, n)
        for v, c in [
            (near, "new"),
            (last[people] > obs, "ret"),
            ((last[people] > obs) & near, "retnew"),
            (first[people] == obs, "first"),
        ]:
            val = (count(key, n, v) + 0.5) / (cnt + 1)
            links(k + c, val[A])
    lo = -mx(u, m, -p)
    av = count(u, m, p) / un.clip(1)
    # Reuse the product/customer sorted adjacency, restricting to dates <= t.
    order = g.order[g.order < e]
    ppx = p[order]
    uix = u[order]
    for width in [24, 250, 2500]:
        group = np.arange(m, dtype="i") // width
        ng = group.max() + 1
        ix = group[us]
        valid = un > 0
        N = count(group, ng, valid)
        mat["size" + str(width)] = N[ix] / width
        for val, k in [
            (lo, "id"),
            (av, "avg"),
            (np.log1p(un), "ct"),
            (np.log1p(up), "rc"),
            (t - first, "age"),
        ]:
            avg = count(group, ng, np.nan_to_num(val)) / (N.clip(1))
            mat[k + "c" + str(width)] = avg[ix]
            mat[k + "cd" + str(width)] = val[us] - avg[ix]
        qs = quantiles(lo, width, [5, 15, 50, 80])
        for qq, center in zip([5, 15, 50, 80], qs):
            cut = center[ix]
            mat["df" + str(width) + "_" + str(qq)] = lo[us] - cut
            mat["absdf" + str(width) + "_" + str(qq)] = abs(lo[us] - cut)
            mat["rel" + str(width) + "_" + str(qq)] = (lo[us] + 100) / (cut + 100)
        mat["spread" + str(width)] = (qs[3] - qs[0])[ix]
        mat["breadth" + str(width)] = (lo[us] - qs[1][ix]) / (1 + (qs[3] - qs[1])[ix])
        gi = group[uix]
        ind = np.flatnonzero(np.r_[True, (ppx[1:] != ppx[:-1]) | (gi[1:] != gi[:-1])])
        k = np.diff(np.r_[ind, len(gi)])
        a = np.empty(e, "f")
        a[order] = np.repeat(k, k)
        mean = count(p, n, a) / pn.clip(1)
        mat["concentration" + str(width)] = mx(u, m, a)[us]
        mat["density" + str(width)] = mx(u, m, a / mean[p].clip(1))[us]
        mat["density2" + str(width)] = mx(u, m, a / np.sqrt(1 + pn[p]))[us]
        mat["cohort" + str(width)] = count(u, m, a > 1)[us] / un[us]
        prod["nearness" + str(width)] = mean[ps]
        prod["peak" + str(width)] = mx(p, n, a)[ps]
        prod["uniq" + str(width)] = count(ppx[ind], n)[ps] / pn[ps].clip(1)
        prod["rec" + str(width)] = count(pi, n, (a[s:] > 1))[ps] / pp[ps].clip(1)
        prod["rel" + str(width)] = count(pi, n, a[s:])[ps] / (pp[ps] * mean[ps]).clip(1)
    return pd.DataFrame(mat).astype("f"), pd.DataFrame(prod).astype("f")
