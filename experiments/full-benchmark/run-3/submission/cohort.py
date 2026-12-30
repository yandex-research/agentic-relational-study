"""Local statistics in book and customer key space, from historical edges only."""

import numpy as np
import pandas as pd


def user_cohort(R, nu, npd, t, users):
    m = R["day"] <= t
    u = R["u"][m]
    p = R["p"][m]
    age = t - R["day"][m]
    pmin = np.full(nu, 2**30, np.int32)
    np.minimum.at(pmin, u, p)
    uhi = np.full(npd, -1, np.int32)
    np.maximum.at(uhi, p, u)
    sel = pmin[u] == p
    page = np.full(nu, 9999, np.int32)
    np.minimum.at(page, u[sel], age[sel])
    pmin[pmin == 2**30] = -1
    deg = np.bincount(u, minlength=nu)
    D = {}
    i = users.astype(np.int32)
    ip = pmin[i]
    D["pmage"] = page[i]
    D["pmaxuid"] = uhi[ip]
    D["pm_diff"] = uhi[ip] - i
    for w in [31, 501]:
        lim = pd.Series(uhi).rolling(w, center=True, min_periods=1).max().to_numpy()
        D["pkeydensity" + str(w)] = lim[ip] - i
        D["pkeycohort" + str(w)] = lim[ip] - uhi[ip]
    # proximity in acquisition cohorts and frequency of co-reviewing
    for direct in [-1, 1]:
        prefix = "l" if direct < 0 else "r"
        near = np.zeros(len(i))
        dmin = np.full(len(i), 9999)
        pidgap = np.full(len(i), 9999999)
        miss = np.zeros(len(i))
        ct = np.zeros(len(i))
        dc = np.zeros(len(i))
        same = np.zeros(len(i))
        for step in range(1, 13):
            b = (i + direct * step) % nu
            gap = pmin[b] - ip
            near += (np.abs(gap) < 100) & (pmin[b] != -1)
            pidgap = np.minimum(pidgap, np.abs(gap))
            miss += pmin[b] == -1
            same += gap == 0
            dmin = np.minimum(dmin, page[b])
            ct += page[b] < 91
            dc += np.log(1 + deg[b])
            if step <= 2:
                D[prefix + str(step) + "age"] = page[b]
                D[prefix + str(step) + "n"] = deg[b]
            if step in [4, 12]:
                k = prefix + str(step)
                for name, val in [
                    ("close", near),
                    ("gap", pidgap),
                    ("miss", miss),
                    ("same", same),
                    ("recent", dmin),
                    ("act", ct),
                    ("deg", dc),
                ]:
                    D[k + name] = val.copy()
    return pd.DataFrame(D, index=users, dtype="float32")
