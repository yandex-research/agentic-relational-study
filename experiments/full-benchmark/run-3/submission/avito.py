"""Avito: forecasting browsing intensity, click propensity, and per-ad CTR."""

import gc
import sys

import numpy as np
import pandas as pd
import polars as pl
from common import Data, cat, log, xgb
from groups import Group, dense, keys
from scipy.special import expit, logit

START_DATE = pd.Timestamp("2015-04-25")
DAY = 86400


def data(d):
    info = d.db("UserInfo").sort("UserID").drop("UserID").fill_null(-1).to_pandas()
    for k in info.columns:
        info[k + "pop"] = info.groupby(k)[k].transform("size")
    locs = d.db("Location").sort("LocationID")
    cat = d.db("Category").sort("CategoryID")
    pid = cat["ParentCategoryID"].to_numpy()
    reg = locs["RegionID"].fill_null(-1).to_numpy()
    ads = d.db("AdsInfo").sort("AdID")
    meta = ads.filter(pl.col("IsContext") == 1).to_pandas().set_index("AdID")
    meta["nword"] = meta.Title.str.count(" ")
    meta["nchar"] = meta.Title.str.len()
    meta["ndig"] = meta.Title.str.count("[0-9]")
    meta["upper"] = meta.Title.str.count("[A-ZА-Я]")
    meta["latin"] = meta.Title.str.count("[A-Za-z]")
    meta["title_freq"] = meta.groupby("Title").Price.transform("size")
    meta["price_freq"] = meta.groupby("Price").Price.transform("size")
    meta["price_rel"] = meta.Price / (meta.groupby("CategoryID").Price.transform("median") + 1)
    meta["title_p"] = meta.Price / (meta.groupby("Title").Price.transform("mean") + 1)
    meta["zero"] = (meta.Price < 2).astype(int)
    meta["title"] = keys(meta.Title)
    meta["cat_freq"] = meta.groupby("CategoryID").Price.transform("size")
    meta["parent"] = pid[meta.CategoryID.fillna(0).to_numpy(dtype="int32")]
    meta = meta.drop(columns=["Title", "LocationID", "IsContext"])

    def A(col):
        return ads[col].fill_null(-1).to_numpy().astype("int32")

    a_price = np.log1p(
        ads["Price"].fill_null(0).clip(lower_bound=0, upper_bound=1e8).to_numpy()
    ).astype("float32")
    a_cat = A("CategoryID")
    a_loc = A("LocationID")

    def read(name, tc):
        tb = d.db(name, tc).sort(tc)
        return tb.with_columns(
            (pl.col(tc) - START_DATE).dt.total_seconds().cast(pl.Int32).alias("sec")
        ).drop(tc)

    ss = read("SearchStream", "SearchDate")
    s = read("SearchInfo", "SearchDate")

    def records(tb, rename):
        return {k: tb[v].fill_null(-1).to_numpy().astype("int32") for k, v in rename.items()}

    s = s.with_columns(pl.col("SearchQuery").str.len_chars().fill_null(0).alias("qlen"))
    H = records(
        s,
        dict(
            u="UserID",
            s="SearchID",
            t="sec",
            ip="IPID",
            login="IsUserLoggedOn",
            cat="CategoryID",
            loc="LocationID",
            qlen="qlen",
        ),
    )
    H["q"] = keys(s["SearchQuery"].to_numpy())
    H["parent"] = pid[H["cat"]]
    H["region"] = reg[H["loc"]]
    # all impressions at a given search have its timestamp
    ss = ss.filter(pl.col("AdID").is_not_null() & pl.col("SearchID").is_not_null())
    a = ss.filter(pl.col("ObjectType") == 3)
    M = records(a, dict(s="SearchID", a="AdID", t="sec", pos="Position"))
    M["ctr"] = a["HistCTR"].fill_null(0).to_numpy().astype("float32")
    M["click"] = a["IsClick"].fill_null(0).to_numpy().astype("int8")
    ns = max(H["s"].max(), M["s"].max(), ss["SearchID"].max()) + 1
    S = H["s"]
    q = dense(ns, S, np.arange(len(S)), fill=-1, dtype="int32")[M["s"]]
    good = q >= 0
    q = q[good]
    M = {k: v[good] for k, v in M.items()}
    for k in ["u", "ip", "cat", "loc", "qlen", "login", "region"]:
        M[k] = H[k][q]
    for k, a in [
        ("clicks", M["click"]),
        ("ctr", M["ctr"]),
        ("context", np.ones(len(q))),
        ("secctr", M["ctr"] * (M["pos"] == 7)),
    ]:
        H[k] = np.bincount(q, weights=a, minlength=len(S)).astype("float32")
    H["ctrmax"] = np.zeros(len(S), dtype="float32")
    np.maximum.at(H["ctrmax"], q, M["ctr"])
    H["nads"] = np.bincount(ss["SearchID"].to_numpy(), minlength=ns)[S].astype("int32")
    H["regular"] = H["nads"] - H["context"]
    H["typed"] = (H["qlen"] > 0).astype("int8")
    H["firstpos"] = (H["secctr"] == 0).astype("int8")
    H["noad"] = (H["nads"] == 0).astype("int8")
    H["empty"] = (H["context"] == 0).astype("int8")
    M["price"] = a_price[M["a"]]
    M["acat"] = a_cat[M["a"]]
    M["match"] = (M["acat"] == M["cat"]).astype("int8")
    for k in ["nads", "regular", "context", "typed"]:
        M[k] = H[k][q]

    def browse(tb):
        x = records(tb, dict(u="UserID", t="sec", a="AdID", ip="IPID"))
        i = x["a"]
        x["cat"] = a_cat[i]
        x["loc"] = a_loc[i]
        x["price"] = a_price[i]
        x["parent"] = pid[x["cat"]]
        x["region"] = reg[x["loc"]]
        x["zero"] = (x["price"] == 0).astype("int8")
        return x

    V = browse(read("VisitStream", "ViewDate"))
    P = browse(read("PhoneRequestsStream", "PhoneRequestDate"))
    for tb in [H, V, P, M]:
        # sorting by id and decreasing timestamp facilitates prefix selection
        ok = tb["u"] >= 0
        order = np.lexsort((-tb["t"], tb["u"])).astype("int32")
        tb["order"] = order[ok[order]]
    M["adorder"] = np.lexsort((-M["t"], M["a"])).astype("int32")
    log("read events", len(V["u"]), len(H["u"]), len(M["u"]))
    return info, meta, H, V, P, M


def window(x, t, order="order", h=None):
    o = x[order]
    v = x["t"][o]
    sel = v <= t
    if h is not None:
        sel &= v > t - h
    return o[sel]


def profile(D, pre, g, x, idx, age, express=False):
    # age in seconds; characterize sessions at several resolutions
    gap = np.diff(age, prepend=0)
    gap[g.s] = 0
    D[pre + "n"] = g.cnt
    D[pre + "last"] = age[g.s]
    D[pre + "first"] = age[g.e]
    D[pre + "lifetime"] = age[g.e] - age[g.s]
    D[pre + "meanage"] = g.mean(age)
    if not express:
        D[pre + "gapmax"] = g.max(gap)
        D[pre + "age2"] = g.nth(age, 2)
        D[pre + "age5"] = g.nth(age, 5)
        D[pre + "stdage"] = g.std(age)
        D[pre + "gapshort"] = g.sum((gap > 0) & (gap < 10)) / g.cnt
        D[pre + "gapsame"] = g.sum(gap == 0) / g.cnt
        D[pre + "gapmed"] = g.sum((gap > 0) & (gap < 60)) / g.cnt
        D[pre + "g_mu"] = g.mean(np.log1p(gap))
        D[pre + "active_time"] = g.sum(np.minimum(gap, 900))
        D[pre + "last_hour"] = (x["t"][idx[g.s]] // 3600) % 24
        D[pre + "night"] = g.mean(((x["t"][idx] // 3600) % 24) < 6)
        D[pre + "days_covered"] = age[g.e] // DAY + 1
    for name in ["day", "session"]:
        change = (age[1:] // DAY != age[:-1] // DAY) if name == "day" else (gap[1:] > 1800)
        ss = np.r_[True, change]
        ss[g.s] = True
        s = np.flatnonzero(ss)
        e = np.r_[s[1:] - 1, len(idx) - 1]
        # group boundaries in list of sessions
        gs = Group(np.repeat(g.id, g.cnt)[s])
        key = pre + name
        D[key + "s"] = gs.cnt
        D[key + "intensity"] = g.cnt / gs.cnt
        if not express or name == "session":
            dur = age[e] - age[s]
            size = e - s + 1
            D[key + "max"] = gs.max(size)
            D[key + "last"] = size[gs.s]
            D[key + "repeat"] = gs.mean(size > 1)
            D[key + "repeat5"] = gs.mean(size >= 5)
            D[key + "dur"] = gs.mean(dur)
            D[key + "dlast"] = dur[gs.s]
            D[key + "durmax"] = gs.max(dur)
            if not express:
                D[key + "first"] = size[gs.e]
                D[key + "sd"] = gs.std(size)
                D[key + "lastgap"] = gs.nth(age[s], 2) - age[e[gs.s]]
                if "a" in x:
                    distinct = x["a"][idx[s]] != x["a"][idx[e]]
                    D[key + "diff"] = gs.mean(distinct)
                    D[key + "diff_last"] = distinct[gs.s]
                if "clicks" in x:
                    c = np.add.reduceat(x["clicks"][idx], s)
                    D[key + "clicked"] = gs.sum(c > 0)
                    D[key + "c2"] = gs.sum(c > 1)
                    D[key + "click_prop"] = gs.mean(c > 0)


def user_table(tb, pref, t, trange, metrics, full=True):
    idx = window(tb, t)
    u = tb["u"][idx]
    age = t - tb["t"][idx]
    g = Group(u)
    D = {}
    profile(D, "", g, tb, idx, age, express=not full)
    for k, ops in metrics.items():
        g.agg(D, k, tb[k][idx], ops)
    for name in ["ip", "a", "cat", "loc"] if "a" in tb else ["ip", "q", "cat", "loc"]:
        a = tb[name][idx] + 1
        D[name + "unique"] = g.nunique(a)
        D[name + "ratio"] = D[name + "unique"] / g.cnt
        if name in ["a", "cat", "q"]:
            change = np.r_[False, a[1:] != a[:-1]]
            change[g.s] = False
            D[name + "change"] = g.mean(change)
            D[name + "repeatlast"] = g.mean(a == np.repeat(a[g.s], g.cnt))
    if full:
        for h in [10 * 60, 3600, 6 * 3600, DAY, 2 * DAY, 3 * DAY, 4 * DAY, 7 * DAY, 10 * DAY]:
            sel = age < h
            D["n" + str(h)] = g.sum(sel)
            if "clicks" in tb:
                D["clicks" + str(h)] = g.sum(sel * tb["clicks"][idx])
                D["ctr" + str(h)] = g.sum(sel * tb["ctr"][idx])
        D["dayrate"] = g.cnt / (np.minimum(trange, age[g.e] / DAY + 1))
        D["aggratio"] = (D["n345600"] + 1) / (g.cnt + 2)
        D["rate4"] = (D["n345600"] + 1) / (np.minimum(4, age[g.e] / DAY + 1))
        dd = tb["t"][idx] // DAY
        wd = (dd + 5) % 7 >= 5
        D["wk"] = g.mean(wd)
        D["workhour"] = g.mean((tb["t"][idx] % DAY < 3600 * 18) & ~wd)
        # strength by category, geography and IP, smoothed on historical activity
        for k in ["cat", "loc", "ip"]:
            val = tb[k][idx] + 1
            count = np.bincount(val)
            freq = count[val]
            D[k + "freq"] = g.mean(np.log(freq))
            D[k + "freqlast"] = freq[g.s]
            if "clicks" in tb:
                clicks = np.bincount(val, weights=tb["clicks"][idx])
                gc = (clicks[val] + 30) / (freq + 3000)
                D[k + "clickrate"] = g.mean(gc)
                D[k + "clicklast"] = gc[g.s]
                D[k + "expected"] = g.sum(gc)
    # Restricted view for recent activity
    if full:
        j = age < 4 * DAY
        vr = idx[j]
        gg = Group(u[j])
        E = {}
        profile(E, "", gg, tb, vr, age[j], express=True)
        if "a" in tb:
            E["aunique"] = gg.nunique(tb["a"][vr] + 1)
            E["aratio"] = E["aunique"] / gg.cnt
        for k in ["cat", "ip", "loc"]:
            E[k + "unique"] = gg.nunique(tb[k][vr] + 1)
        for k in metrics:
            if k not in ["cat", "loc", "ip", "parent", "region"]:
                E[k + "mean"] = gg.mean(tb[k][vr])
        ids = np.searchsorted(g.id, gg.id)
        for k, v in E.items():
            D["r_" + k] = dense(len(g.id), ids, v, np.nan)
    return pd.DataFrame(D, index=g.id, dtype="float32").add_prefix(pref + "_")


def user_features(info, H, V, P, M, t):
    hr = t // DAY
    basic = {"cat": "last first", "loc": "last", "parent": "last", "region": "last"}
    s = user_table(
        H,
        "s",
        t,
        hr,
        dict(
            basic,
            clicks="sum max mean last",
            ctr="sum max mean last",
            ctrmax="mean max",
            secctr="mean",
            context="mean sum last",
            nads="sum mean std max",
            regular="mean",
            typed="mean",
            qlen="max mean",
            login="last mean",
            firstpos="mean",
            noad="mean",
            empty="mean",
        ),
    )
    v = user_table(V, "v", t, hr, dict(basic, price="max min last mean std", zero="mean"))
    p = user_table(P, "p", t, hr, dict(basic, price="mean last", zero="mean"), full=False)
    im = user_table(
        M,
        "m",
        t,
        hr,
        dict(ctr="mean max std min last", match="mean", click="mean sum", price="mean", pos="mean"),
        full=False,
    )
    ic = M["order"]
    ic = ic[(M["t"][ic] <= t) & (M["click"][ic] == 1)]
    cg = Group(M["u"][ic])
    C = {}
    C["sinceclick"] = t - M["t"][ic[cg.s]]
    C["lastctr"] = M["ctr"][ic[cg.s]]
    C["meanctr"] = cg.mean(M["ctr"][ic])
    C["distinct"] = cg.nunique(M["a"][ic])
    C["clickdays"] = cg.nunique(M["t"][ic] // DAY)
    C["pos"] = cg.mean(M["pos"][ic])
    C["clicksame"] = cg.cnt / C["distinct"]
    c = pd.DataFrame(C, index=cg.id, dtype="float32")
    X = pd.concat([info.astype("float32"), s, v, p, im, c], axis=1).loc[info.index]
    extra = {}

    def col(k):
        return X[k].fillna(0).to_numpy()

    for k in ["s", "v", "p", "m"]:
        extra["has" + k] = col(k + "_n") > 0
    for a, b in [("s", "v"), ("p", "v"), ("p", "s"), ("m", "s"), ("v", "m")]:
        for k in ["n", "sessions", "days"]:
            x, y = col(a + "_" + k), col(b + "_" + k)
            extra[a + b + k] = (x + 0.5) / (y + 0.5)
        extra[a + b + "_gap"] = X[a + "_last"] - X[b + "_last"]
    for a, b in [("s", "v"), ("p", "v"), ("p", "s")]:
        for k in ["cat", "loc"]:
            extra[a + b + "same" + k] = X[a + "_" + k + "_last"] == X[b + "_" + k + "_last"]
    for suf in ["", str(DAY), str(4 * DAY)]:
        c = col("s_clicks" + (suf or "_sum"))
        h = col("s_ctr" + (suf or "_sum"))
        n = col("s_n" + suf)
        v = col("v_n" + suf)
        extra["c_h" + suf] = (c + 0.45) / (h + 0.8)
        extra["c_n" + suf] = (c + 0.3) / (n + 25)
        extra["c_v" + suf] = (c + 0.5) / (v + 50)
        extra["h_s" + suf] = (h + 0.2) / (n + 10)
        extra["v_s" + suf] = (v + 2) / (n + 2)
        extra["c_x" + suf] = (c + 0.25) / np.sqrt(n + 50)
        extra["csmooth" + suf] = (c + 1) / (n + 60) * (np.maximum(1, n)) ** 0.45
    extra["prevctr"] = (col("s_clicks_sum") + 0.75) / (col("s_context_sum") + 100)
    extra["globalhour"] = hr
    # device-level shrinkage summaries from the frozen history
    for k in ["UserAgentFamilyID", "UserDeviceID", "UserAgentOSID", "UserAgentID"]:
        ki = keys(X[k])
        counts = np.bincount(ki)

        def agg(v, ki=ki):
            return np.bincount(ki, weights=v)

        n = agg(col("s_n"))
        v = agg(col("v_n"))
        a = agg(col("s_n") > 0)
        b = agg(col("v_n") > 0)
        extra[k + "sint"] = ((n + 2000) / (a + 60))[ki]
        extra[k + "vint"] = ((v + 3000) / (b + 60))[ki]
        extra[k + "srate"] = ((a + 50) / (counts + 100))[ki]
        extra[k + "vrate"] = ((b + 50) / (counts + 100))[ki]
        extra[k + "clickrate"] = ((agg(col("s_clicks_sum")) + 50) / (n + 5000))[ki]
        extra[k + "repeat"] = ((agg(col("v_aunique") > 1) + 90) / (b + 100))[ki]
        extra[k + "multiclick"] = ((agg(col("s_clicks_sum") > 1) + 4) / (a + 100))[ki]
    return pd.concat([X, pd.DataFrame(extra, index=X.index, dtype="float32")], axis=1)


def ad_features(meta, H, V, P, M, t):
    ix = window(M, t, "adorder")
    a = M["a"][ix]
    g = Group(a)
    age = t - M["t"][ix]
    D = {}
    profile(D, "", g, M, ix, age)
    ctr = M["ctr"][ix]
    cl = M["click"][ix]
    for k in [
        "ctr",
        "click",
        "pos",
        "match",
        "login",
        "qlen",
        "regular",
        "context",
        "typed",
        "nads",
    ]:
        g.agg(
            D,
            k,
            M[k][ix],
            "mean max min first last std sum" if k in ["ctr", "click", "pos"] else "mean last",
        )
    for k in ["u", "ip", "loc", "cat", "region"]:
        D[k + "uniq"] = g.nunique(M[k][ix] + 1)
        D[k + "frac"] = D[k + "uniq"] / g.cnt
    D["max_ago"] = g.mean(age / DAY)
    D["n1"] = g.sum(age < DAY)
    D["n2"] = g.sum(age < DAY * 2)
    D["n4"] = g.sum(age < DAY * 4)
    D["rate"] = (g.cnt + 1) / (age[g.e] / DAY + 1)
    D["rate_full"] = g.cnt / (t / DAY)
    D["rate_est"] = g.cnt / np.minimum(t / DAY, age[g.e] / DAY + 1)
    D["rate_est4"] = D["n4"] / np.minimum(4, age[g.e] / DAY + 1)
    D["span_rate"] = g.cnt / ((age[g.e] - age[g.s]) / DAY + 1)
    D["ctrshort"] = g.sum(cl) / (g.cnt + 10)
    D["clicks2"] = g.sum(cl * (age < DAY * 2))
    D["clicks4"] = g.sum(cl * (age < DAY * 4))
    D["ctr4"] = D["clicks4"] / (D["n4"] + 5)
    D["shrunk"] = (g.sum(cl) + g.mean(ctr) * 0.55 * 120) / (g.cnt + 120)
    D["mixrate"] = 0.7 * D["rate_est4"] + 0.3 * D["rate_est"] + 0.3
    D["expected"] = D["mixrate"] * 4 * D["shrunk"]
    D["proxy"] = (1 + 0.8 * D["expected"]) / (4 * D["mixrate"])
    D["relvol"] = (D["rate_est4"] + 0.5) / (D["rate_est"] + 0.5)
    D["trend"] = (D["n1"] + 0.5) / (D["n4"] + 2)
    D["night"] = g.mean((M["t"][ix] % DAY) < DAY / 4)
    D["nweek"] = g.sum(((M["t"][ix] // DAY + 5) % 7) >= 5)
    D["weekend"] = D["nweek"] / g.cnt
    for h in [1, 2, 4, 7]:
        sel = age < DAY * h
        idx = ix[sel]
        gg = Group(a[sel])
        ids = np.searchsorted(g.id, gg.id)
        E = {}
        E["n"] = gg.cnt
        E["ctr"] = gg.mean(M["ctr"][idx])
        E["pos"] = gg.mean(M["pos"][idx])
        E["users"] = gg.nunique(M["u"][idx] + 1)
        E["loc"] = gg.nunique(M["loc"][idx] + 1)
        E["c"] = gg.sum(M["click"][idx])
        E["int"] = E["n"] / E["users"]
        E["avg_age"] = gg.mean(age[sel])
        E["var_age"] = gg.std(age[sel])
        E["max_age"] = age[sel][gg.e]
        for k, v in E.items():
            D[f"w{h}" + k] = dense(len(g.id), ids, v, np.nan)
    for k, h in [("fast", DAY), ("medium", DAY * 3), ("slow", DAY * 6)]:
        w = np.exp(-age / h)
        D[k] = g.sum(w)
        D[k + "n"] = D[k] / (1 - np.exp(-(age[g.e] + DAY) / h))
        D[k + "ctr"] = g.sum(w * ctr) / (g.sum(w) + 1e-8)
    x = pd.DataFrame(D, index=g.id, dtype="float32")
    x = meta.join(x, how="left")
    for k in ("title", "CategoryID", "parent"):
        w = x.groupby(k, sort=False)
        agg = w[["n", "n4", "click_sum", "n1"]].transform("sum")
        size = w.Price.transform("size")
        x[k + "_live"] = w.n.transform("count") / size
        x[k + "_other"] = (agg.n - x.n.fillna(0)) / (size + 0.01)
        x[k + "_intensity"] = agg.n4 / (size + 0.01)
        x[k + "_ctr"] = (agg.click_sum + 0.6) / (agg.n + 100)
        x[k + "_relative"] = x.n4 / (agg.n4 + 1)
    return x.drop(columns=["title"]).astype("float32")


def labels(X, M, H, V, t):
    # Used only to construct supervised training rows, t+4 days <= freeze.
    def future(tb):
        return (tb["t"] > t) & (tb["t"] <= t + DAY * 4)

    mv = future(V) & (V["u"] >= 0)
    z = pd.DataFrame({"a": V["a"][mv], "u": V["u"][mv]})
    nv = z.groupby("u").a.nunique()
    cv = z.loc[z.a < 0].groupby("u").size()
    nv.loc[cv.index] -= 1
    mh = future(H) & (H["u"] >= 0)
    c = pd.DataFrame({"u": H["u"][mh], "c": H["clicks"][mh]})
    nc = c.groupby("u").c.sum()
    ma = future(M)
    a = pd.DataFrame({"a": M["a"][ma], "c": M["click"][ma]})
    ar = a.groupby("a").c.mean()
    ar = ar[ar > 0]
    X = X.loc[nc.index.union(nv.index)].copy()
    X["yc"] = nc
    X["yv"] = nv
    return X, ar


def features(d):
    info, meta, H, V, P, M = data(d)
    end = (d.cut - START_DATE).days
    for day in [end] + list(range(end - 4, 0, -1)):
        if (d.work / f"more{day}.parquet").exists():
            continue
        t = day * DAY
        us = user_features(info, H, V, P, M, t)
        ads = ad_features(meta, H, V, P, M, t)
        if day != end:
            assert day + 4 <= end
            ad_aux(ads, M, t).to_parquet(d.work / f"all{day}.parquet")
            us, ya = labels(us, M, H, V, t)
            ads = ads.reindex(ya.index)
            ads["y"] = ya
        us.to_parquet(d.work / f"us{day}.parquet")
        ads.to_parquet(d.work / f"ad{day}.parquet")
        more = opportunities(info, H, V, M, t)
        more.loc[us.index].to_parquet(d.work / f"more{day}.parquet")
        log(day, us.shape, ads.shape)


def opportunities(info, H, V, M, t):
    # Histories of contextual-ad opportunities and browsing by session.
    m = window(M, t)
    u = M["u"][m]
    g = Group(u)
    age = t - M["t"][m]
    c = M["click"][m]
    D = {}
    # smoothed click rates at a range of aggregation levels
    for col in ["cat", "acat", "loc", "a"]:
        k = M[col][m] + 1
        rate = np.bincount(k, weights=c)
        cnt = np.bincount(k)
        smooth = 200 if col == "a" else 1500
        pr = (rate + 0.0059 * smooth) / (cnt + smooth)
        D[col + "rate"] = g.mean(pr[k])
        D[col + "elast"] = pr[k[g.s]]
        D[col + "e"] = g.sum(pr[k])
        D[col + "eff"] = (g.sum(c) + 0.4) / (D[col + "e"] + 0.4)
        D[col + "volume"] = g.mean(np.log(cnt[k]))
    k = M["a"][m].astype(np.int64) * len(info) + u
    first = ~pd.Series(k).duplicated().to_numpy()
    D["unique_ctr"] = g.sum(M["ctr"][m] * first)
    D["unique_exposure"] = g.sum(first)
    D["nondistinct"] = g.sum(c * ~first)
    D["ndfrac"] = g.mean(~first)
    for days in [2, 5]:
        w = np.exp(-age / (DAY * days))
        h = str(days)
        D["ec" + h] = g.sum(w * c)
        D["ex" + h] = g.sum(w * M["ctr"][m])
        D["en" + h] = g.sum(w)
        D["ctr" + h] = (D["ec" + h] + 0.25) / (D["en" + h] + 50)
        D["wclick" + h] = (D["ec" + h] + 0.25) / (D["ex" + h] + 0.5)
    a = pd.DataFrame(D, index=g.id, dtype="float32").add_prefix("opp_")
    frames = [a]
    for pre, tb, k in [("browse", V, "a"), ("search", H, "q")]:
        j = window(tb, t)
        u = tb["u"][j]
        g = Group(u)
        age = t - tb["t"][j]
        diff = np.diff(age, prepend=0)
        diff[g.s] = 0
        val = tb[k][j]
        B = {}
        # repeat views within and across sessions
        nv = np.bincount(val + 1)
        B["pop"] = g.mean(np.log(nv[val + 1]))
        B["poplast"] = nv[val[g.s] + 1]
        if k == "a":
            same = np.r_[False, val[1:] == val[:-1]]
            same[g.s] = False
            B["repeats"] = g.mean(same & (diff > 120))
            B["samehour"] = g.mean(same & (diff < 3600))
            B["repeatday"] = g.sum(same & (diff > 8 * 3600))
            unique = ~pd.Series(val.astype("int64") * len(info) + u).duplicated().to_numpy()
            B["new"] = g.mean(unique)
            B["prev"] = g.max(np.where(unique, age, -1))
            B["dup"] = g.sum(~unique)
            B["newrate"] = g.sum(unique & (age < DAY)) / (g.sum(age < DAY) + 1)
            B["act"] = g.sum(unique & (age < DAY * 4))
            B["perdays"] = g.sum(unique) / (age[g.e] / DAY + 1)
        for gap in [300, 1800, 7200]:
            s = diff > gap
            s[g.s] = True
            ss = np.flatnonzero(s)
            e = np.r_[ss[1:] - 1, len(j) - 1]
            gs = Group(u[ss])
            h = str(gap)
            size = e - ss + 1
            duration = age[e] - age[ss]
            B["single" + h] = gs.mean(size == 1)
            B["multiple" + h] = gs.mean(size > 2)
            B["thru" + h] = gs.mean((size > 2) & (duration > 120))
            B["log" + h] = gs.mean(np.log(size))
            B["dlog" + h] = gs.mean(np.log(duration + 20))
            B["last" + h] = duration[gs.s]
            B["session" + h] = gs.cnt
            if k == "a":
                nd = np.add.reduceat(unique, ss)
                B["norepeat" + h] = gs.mean(nd > 1)
                B["eng" + h] = gs.sum(nd > 3)
                B["max" + h] = gs.max(nd)
                B["rec" + h] = nd[gs.s]
                B["wtd" + h] = (gs.sum(nd > 1) + 4) / (gs.cnt + 5)
        f = pd.DataFrame(B, index=g.id, dtype="float32").add_prefix(pre + "_")
        frames.append(f)
    return pd.concat(frames, axis=1).reindex(info.index)


def ad_aux(ads, M, t):
    # Training labels: all impressions (including ads with no clicks). Estimate
    # the chance of any click and number of clicks from exposure and HistCTR.
    m = (M["t"] > t) & (M["t"] <= t + 4 * DAY)
    a = pd.DataFrame({"a": M["a"][m], "clk": M["click"][m], "hc": M["ctr"][m]})
    y = a.groupby("a").agg(count=("a", "size"), hist=("hc", "sum"), clicks=("clk", "sum"))
    z = ads.reindex(y.index).copy()
    z["y"] = y.clicks / y["count"]
    z["hits"] = y["hist"]
    z["views"] = y["count"]
    return z


def ctr(d, n):
    from common import tab_context

    q = pd.read_parquet(d.work / f"ad{n}.parquet")
    x = pd.concat([pd.read_parquet(d.work / f"all{i}.parquet") for i in range(1, n - 3)])
    y = x.pop("y").values
    c = x.pop("hits").values
    views = x.pop("views").values
    # An auxiliary low-variance CTR label and weight based on a Poisson model
    # of opportunities, in addition to directly learning from realized rates.
    lam = 0.50 * c + 0.0008 * views
    chance = 1 - np.exp(-lam)
    soft = np.log(lam / chance / views)
    smoothed = np.log(np.maximum(1, views * y) / views)
    outs = []
    for i, (target, wt, depth) in enumerate(
        [
            (soft, chance, 6),
            (smoothed, 0.6 * chance + 0.4 * (y > 0), 6),
            (np.log(y.clip(1e-8)), (y > 0) * 1.0, 5),
        ]
    ):
        sel = wt > 0
        pv = cat(
            x[sel],
            target[sel],
            q,
            False,
            it=215 if i != 2 else 155,
            depth=depth,
            lr=0.08,
            wt=wt[sel],
            loss="RMSE",
            params={"rsm": 0.6, "border_count": 64},
            seed=i,
        )
        outs.append(np.exp(pv))
    # Weekends and holidays reduce traffic. Calibration has its largest
    # effect on rarely-shown ads, where click counts tend to be very small.
    raw = outs[0] * 0.35 + outs[1] * 0.25 + outs[2] * 0.40
    # Fit the in-context learner on logged CTR and score the complete
    # contextual-ad catalogue in its fixed database order.
    positive = pd.concat([pd.read_parquet(d.work / f"ad{i}.parquet") for i in range(1, n - 3)])
    target = np.log(positive.pop("y").values)
    tpf = np.exp(tab_context(positive, target, q, binary=False))
    raw = 0.67 * raw + 0.33 * tpf
    adjusted = raw * (1 + 0.18 / (1 + q.n4.fillna(35).values / 140))
    pred = pd.Series(adjusted.clip(0, 1), index=q.index)
    d.output("ad-ctr", pred.reindex(d.query("ad-ctr").AdID).fillna(0.023))


def user_model(d, n):
    from neural import net

    def load(i):
        return pd.concat(
            [pd.read_parquet(d.work / f"{key}{i}.parquet") for key in ("us", "more")], axis=1
        )

    x0 = pd.concat([load(i) for i in range(1, n - 3)])
    q0 = load(n)
    for task in ("user-clicks", "user-visits"):
        click = task == "user-clicks"
        q = q0.reindex(d.query(task).UserID)
        y = x0.yc if click else x0.yv
        s = x0.loc[y.notna().values]
        y = y.dropna().values
        w = np.minimum(1, 0.15 + s.globalhour.values / 6)
        if click:
            labels = np.stack(
                [y >= 1, y >= 1, y >= 2, y >= 2, y >= 3, s.yv > 2, s.yv > 5, s.yv > 25], axis=1
            )
        else:
            labels = np.stack(
                [y >= 2, y >= 2, y >= 3, y >= 5, y >= 10, y >= 20, y >= 40, s.yc > 0], axis=1
            )
        x = s[q.columns]
        log(task, x.shape)
        models = []
        for extra in [False, True]:
            cols = [
                k
                for k in q
                if (not k.startswith("User") or k.endswith("pop"))
                and (extra or not k.startswith(("opp_", "search_", "browse_")))
            ]
            p = net(
                x[cols],
                q[cols],
                labels,
                epochs=7,
                wt=w,
                batch=2048,
                nmodels=5,
                width=192,
                drop=0.42,
                layers=2,
            )
            v = logit(p.clip(1e-6, 1 - 1e-6))
            models.append(
                0.40 * v[:, :2].mean(axis=1) + 0.60 * v[:, 2:4].mean(axis=1)
                if click
                else v[:, 2:6].mean(axis=1)
            )
        tree = []
        # Auxiliary ordinal thresholds increase effective supervision for AUC.
        for threshold in [1, 2] if click else [3, 5, 8]:
            target = y >= threshold
            c = cat(
                x,
                target,
                q,
                it=112,
                depth=5,
                lr=0.08,
                wt=w,
                params={"rsm": 0.36, "border_count": 48},
                seed=threshold,
            )
            u = xgb(
                x,
                target,
                q,
                it=85,
                lr=0.075,
                depth=4,
                wt=w,
                params={"max_bin": 48, "min_child_weight": 12},
                seed=threshold,
            )
            tree.append(0.5 * (logit(c) + logit(u)))
        weight = 0.67 if click else 0.40
        score = weight * np.mean(models, axis=0) + (1 - weight) * np.mean(tree, axis=0)
        # Move the intercept back to the requested threshold.
        d.output(task, expit(score + (-0.78 if click else 0.95)), True)


if __name__ == "__main__":
    d = Data("avito", "--val" in sys.argv)
    features(d)
    gc.collect()
    n = (d.cut - START_DATE).days
    ctr(d, n)
    user_model(d, n)
