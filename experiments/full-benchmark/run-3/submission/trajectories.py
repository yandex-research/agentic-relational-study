"""Season- and traffic-adjusted release and momentum features."""

import numpy as np
import pandas as pd
from groups import Group


def panel(R, t, order, ids):
    # group by book x date to characterize launches, persistence and seasonality
    ix = order[R["day"][order] <= t]
    p = R["p"][ix]
    day = R["day"][ix]
    age = t - day
    F = {}
    g = Group(p)
    count = g.cnt
    chg = np.r_[True, day[1:] != day[:-1]]
    chg[g.s] = True
    s = np.flatnonzero(chg)
    dd = age[s]
    a = Group(p[s])
    cnt = np.diff(np.r_[s, len(p)])
    # natural market share removes day-of-week and platform-wide shocks
    totals = np.bincount(day)
    w = (cnt * 10000 / np.maximum(totals[day[s]], 3000)).astype("float32")
    logcnt = np.log(cnt)
    F["peak"] = a.max(cnt)
    F["initial_day"] = cnt[a.e]
    F["last_day"] = cnt[a.s]
    F["launch"] = a.max(dd)
    a.agg(F, "size", cnt, "mean std")
    F["peakshr"] = F["peak"] / count
    F["dlog"] = a.mean(logcnt)
    F["peak_age"] = a.min(np.where(np.repeat(F["peak"], a.cnt) == cnt, dd, 1e8))
    F["wtotal"] = a.sum(w)
    laged = np.repeat(F["launch"], a.cnt) - dd
    for k in [3, 7, 28, 91, 365]:
        F["launch" + str(k)] = a.sum(cnt * (laged < k))
        F["psince" + str(k)] = F["launch" + str(k)] / count
    for k in [7, 21, 42, 91, 182, 365]:
        active = dd < k
        F["peak" + str(k)] = a.max(cnt * active)
        F["w" + str(k)] = a.sum(w * active)
        F["wage" + str(k)] = a.sum(dd * w * active) / (F["w" + str(k)] + 0.03)
        F["wpeak" + str(k)] = a.max(w * active) / (F["w" + str(k)] + 0.03)
        F["npeak" + str(k)] = a.sum(active & (cnt >= 3))
        F["av" + str(k)] = a.sum(cnt * active) / np.maximum(1, a.sum(active))
    for k in [4, 10, 20, 45, 95, 220, 450]:
        c = np.exp(-dd / k)
        key = "exp" + str(k)
        F[key + "n"] = a.sum(cnt * c)
        F[key + "w"] = a.sum(w * c)
        F[key + "d"] = a.sum(c)
        F[key + "rate"] = F[key + "w"] / (k * (1 - np.exp(-(F["launch"] + 3) / k)))
        F[key + "age"] = a.sum(c * w * dd) / (F[key + "w"] + 0.05)
    F["expvel"] = F["exp10rate"] / (F["exp45rate"] + 0.02)
    F["tr"] = F["exp45rate"] / (F["exp220rate"] + 0.02)
    F["ref"] = F["exp45w"] * 0.98 + F["exp20w"] * 1.04 + F["exp95w"] * 0.27 + F["exp220w"] * 0.04
    # Event timing within the reporting week
    gap = np.diff(dd, prepend=0)
    gap[a.s] = 0
    F["loggap"] = a.mean(np.log1p(gap))
    F["logsd"] = a.std(np.log1p(gap))
    for k in [15, 45, 91]:
        F["gap" + str(k)] = a.min(np.where(gap > k, dd - gap, 1e7))
    for j in [0, 1, 2, 3]:
        F["wk" + str(j)] = a.sum(w * (dd // 7 == j))
        F["m" + str(j)] = a.sum(w * (dd // 30 == j))
    for k in ["v", "arc", "stars", "school", "gift"]:
        val = R[k][ix]
        F[k + "first"] = g.max(age * val)
        F[k + "last"] = g.min(np.where(val > 0, age, 10000))
        F[k + "cnt"] = g.sum(val)
        F[k + "exp"] = g.sum(np.exp(-age / 60) * val)
    F["veri_share"] = g.sum(R["v"][ix] * (age < 14)) / np.maximum(1, g.sum(age < 14))
    F["trend_verified"] = F["veri_share"] - g.mean(R["v"][ix])
    return pd.DataFrame(F, index=g.id, dtype="float32").reindex(ids).add_prefix("pnl_")
