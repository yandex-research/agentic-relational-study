"""Reader cohorts, trajectories and book-reader-book signals."""

import numpy as np
import pandas as pd
from groups import Group, dense


def more(R, P, U, t, ids, prod_order, user_order):
    n = len(U)
    m = len(P)
    A = R["u"]
    B = R["p"]
    times = R["day"]
    o = prod_order[times[prod_order] <= t]
    p = B[o]
    u = A[o]
    g = Group(p)
    Udeg = np.bincount(u, minlength=n)
    Pdeg = np.bincount(p, minlength=m)
    udiff = np.diff(u, prepend=0).astype("int32")
    udiff[g.s] = 10**8
    delta = np.minimum(udiff, np.r_[udiff[1:], 10**8])
    nb1 = dense(len(A), o, delta, dtype="int32")
    r = np.r_[udiff[1:], 10**8]
    left = np.r_[10**8, udiff[:-1]]
    rnext = np.r_[r[1:], 10**8]
    nb2 = dense(
        len(A),
        o,
        np.minimum(np.minimum(left + udiff, r + rnext), np.maximum(udiff, r)),
        dtype="int32",
    )
    p0 = dense(m, g.id, g.min(t - times[o]))
    age = dense(m, g.id, g.max(t - times[o]))
    # activity and recency in the two-hop neighbourhood
    ln = np.log1p(Udeg).astype("float32")
    peer = dense(m, g.id, g.sum(ln[u]))
    first = np.zeros(n, dtype="int32")
    np.maximum.at(first, u, t - times[o])
    pexpert = dense(m, g.id, g.sum(Udeg[u] > 15))
    phigh = dense(m, g.id, g.sum(Udeg[u] > 50))
    onetime = dense(m, g.id, g.sum(Udeg[u] == 1))
    pearly = dense(m, g.id, g.sum(first[u] < 120))
    year = dense(m, g.id, g.sum(t - times[o] < 365))
    recent = dense(m, g.id, g.sum(t - times[o] < 91))
    logt = dense(m, g.id, g.sum(R["loglen"][o]))
    score = dense(m, g.id, g.sum(R["rating"][o]))
    pverified = dense(m, g.id, g.sum(R["v"][o]))
    tags = P.cat.to_numpy(dtype="int32")
    tag = tags[p]
    k = np.bincount(tag)
    tagPrice = np.bincount(tag, weights=R["logprice"][o]) / np.maximum(1, k)
    tagRevs = np.bincount(tag, weights=ln[u]) / np.maximum(1, k)
    tagOld = np.bincount(tag, weights=first[u] < 180) / np.maximum(1, k)
    keep = np.zeros(n, bool)
    keep[ids] = True
    j = user_order[(times[user_order] <= t) & keep[A[user_order]]]
    u = A[j]
    p = B[j]
    g = Group(u)
    age0 = t - times[j]
    D = {}
    for key, v in [("nb1", nb1[j]), ("nb2", nb2[j])]:
        g.agg(D, key, v, "min mean last max")
        D[key + "_close"] = g.mean(v <= 2)
        D[key + "_near"] = g.mean(v < 20)
        z = np.log1p(v)
        D[key + "_log"] = g.mean(z)
        D[key + "_std"] = g.std(z)
        D[key + "_old"] = g.max(np.where(v <= 3, age0, -1))
        D[key + "_new"] = g.min(np.where(v <= 3, age0, 5000))
    D["maxpid_close"] = g.max(np.where(nb1[j] < 5, p, -1))
    D["minpid_close"] = g.min(np.where(nb1[j] < 5, p, 1e7))
    den = np.maximum(Pdeg[p] - 1, 1)
    for key, val in [
        ("peerAct", (peer[p] - ln[u]) / den),
        ("pearly", (pearly[p] - (first[u] < 120)) / den),
        ("pexp", (pexpert[p] - (Udeg[u] > 15)) / den),
        ("phigh", (phigh[p] - (Udeg[u] > 50)) / den),
        ("ponce", (onetime[p] - (Udeg[u] == 1)) / den),
        ("tagcost", tagPrice[tags[p]]),
        ("tagact", tagRevs[tags[p]]),
        ("tagold", tagOld[tags[p]]),
        ("pyear", np.log1p(year[p])),
        ("pnew", np.log1p(recent[p])),
        ("patage", np.log1p(age[p] - age0)),
        ("newreader", ((age[p] - age0) < 30)),
        ("newreviewer", first[u] - age0 < 30),
        ("lastbuyer", p0[p] == age0),
        ("relscore", (score[p] - R["rating"][j]) / den - R["rating"][j]),
        ("relveri", (pverified[p] - R["v"][j]) / den - R["v"][j]),
        ("rellength", (logt[p] - R["loglen"][j]) / den - R["loglen"][j]),
    ]:
        g.agg(D, key, val, "last mean")
        D[key + "_q"] = g.sum(val * (age0 < 91)) / np.maximum(1, g.sum(age0 < 91))
    # temporal features over distinct reviewing days
    s = np.r_[True, age0[1:] != age0[:-1]]
    s[g.s] = True
    ss = np.flatnonzero(s)
    h = Group(u[ss])
    a = age0[ss]
    cnt = np.diff(np.r_[ss, len(j)])
    day_price = np.add.reduceat(R["price"][j].clip(max=120), ss)
    gap = np.diff(a, prepend=0)
    gap[h.s] = 0
    den = np.maximum(h.cnt - 1, 1)
    D["glog"] = h.sum(np.log1p(gap)) / den
    D["gstd"] = h.std(np.log1p(gap))
    D["grel"] = np.log1p(a[h.s]) - D["glog"]
    D["censor"] = h.sum((gap > 0) & (gap <= np.repeat(a[h.s], h.cnt))) / den
    D["min_gap"] = h.min(np.where(gap > 0, gap, 9999))
    D["run"] = h.max(cnt)
    for days in [2, 7, 30, 91, 180]:
        D["gap_lt" + str(days)] = h.sum((gap > 0) & (gap <= days)) / den
        D["gap_gt" + str(days)] = h.sum(gap > days)
        D["late_gap" + str(days)] = h.min(np.where(gap > days, a - gap, 6000))
    D["price_cv"] = h.std(day_price) / (1 + h.mean(day_price))
    D["day_meanp"] = h.mean(day_price)
    D["day_maxp"] = h.max(day_price)
    D["day_lastp"] = day_price[h.s]
    D["daily_recent"] = h.mean(cnt >= 2)
    D["batch"] = h.mean(cnt > 5)
    D["active_lastmonth"] = h.mean(a < 30)
    for days in [12, 35, 85, 200, 440]:
        w = np.exp(-a / days)
        k = "ex" + str(days)
        D[k + "n"] = h.sum(w * cnt)
        D[k + "d"] = h.sum(w)
        D[k + "p"] = h.sum(w * day_price)
        D[k + "avg"] = h.sum(w * day_price) / (h.sum(w * cnt) + 0.01)
    D["trend_cnt"] = D["ex35n"] / (D["ex200n"] + 0.1)
    D["trend_day"] = D["ex35d"] / (D["ex200d"] + 0.1)
    D["trend_pr"] = D["ex35p"] / (D["ex200p"] + 1)
    for period in [7, 28, 91]:
        pos = np.r_[True, a[1:] // period != a[:-1] // period]
        pos[h.s] = True
        start = np.flatnonzero(pos)
        gp = Group(u[ss][pos])
        k = "period" + str(period)
        D[k + "num"] = gp.cnt
        D[k + "review"] = gp.mean(np.add.reduceat(cnt, start))
        D[k + "day"] = gp.mean(np.diff(np.r_[start, len(a)]))
        D[k + "cv"] = gp.std(np.add.reduceat(day_price, start)) / (
            1 + gp.mean(np.add.reduceat(day_price, start))
        )
        D[k + "max"] = gp.max(np.add.reduceat(cnt, start))
        D[k + "rate"] = gp.cnt / (a[h.e] + period)
    return pd.DataFrame(D, index=g.id, dtype="float32").reindex(ids)
