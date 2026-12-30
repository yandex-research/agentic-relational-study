"""H&M: multi-channel item demand and customer return propensity."""

import gc
import sys

import numpy as np
import pandas as pd
import polars as pl
from common import Data, log, xgb
from groups import Group, dense, keys


def data(d):
    p = d.db("article").sort("article_id").to_pandas()
    u = d.db("customer").sort("customer_id").to_pandas()
    for k in ("index_code", "product_group_name", "prod_name"):
        p[k] = keys(p[k])
    p["n_desc"] = p.detail_desc.str.len()
    p = p.select_dtypes(include="number").astype("float32")
    p.columns = ["s_" + k for k in p.columns]
    for k in ["s_product_code", "s_prod_name", "s_product_type_no", "s_department_no"]:
        p[k + "_freq"] = p.groupby(k)[k].transform("size").astype("float32")
    for k in ("club_member_status", "fashion_news_frequency", "postal_code"):
        u[k] = keys(u[k])
    u["zipn"] = u.groupby("postal_code").age.transform("size")
    u["zipage"] = u.groupby("postal_code").age.transform("mean")
    u["zipactive"] = u.Active.fillna(0).groupby(u.postal_code).transform("mean")
    u = u.fillna(-1)
    t = d.db("transactions", "t_dat").sort("t_dat")
    z = t["t_dat"].to_numpy().astype("datetime64[D]")
    start = pd.Timestamp(z.min())
    t = t.with_columns(((pl.col("t_dat") - start).dt.total_days()).cast(pl.Int32).alias("day"))
    r = {
        k: t[col].to_numpy().astype(dtype)
        for k, col, dtype in [
            ("u", "customer_id", "int32"),
            ("p", "article_id", "int32"),
            ("day", "day", "int32"),
            ("price", "price", "float32"),
            ("channel", "sales_channel_id", "int8"),
        ]
    }
    r["channel"] -= 1
    r["cents"] = np.rint(r["price"] * 59000).astype("int32")
    log("transactions", len(r["p"]), start)
    return r, p, u, start


def cube(r, n):
    # daily item panels; row 0 is the first day of available history.
    result = []
    for ch in [0, 1]:
        mask = r["channel"] == ch
        key = (r["day"][mask] * n + r["p"][mask]).astype(np.int32)
        size = (r["day"].max() + 1) * n
        C = np.bincount(key, minlength=size).astype("float32")
        S = np.bincount(key, weights=r["price"][mask], minlength=size).astype("float32")
        M = np.zeros(size, dtype="float32")
        np.maximum.at(M, key, r["price"][mask])
        result.append(tuple(v.reshape(-1, n) for v in (C, S, M)))
    return result


def item_feat(r, p, u, panels, t):
    valid = (
        panels[0][0][t - 14 : t + 1].sum(axis=0) + panels[1][0][t - 14 : t + 1].sum(axis=0)
    ) > 0
    ids = np.flatnonzero(valid)
    X = {}
    # Chronological arrays, last column most recent.
    (N0, S0, M0), (N1, S1, M1) = [tuple(a[: t + 1, valid].T for a in v) for v in panels]
    Z0, Z1 = [q[0][: t + 1].sum(axis=1) for q in panels]

    def sums(arr, day):
        return arr[:, -day:].sum(axis=1)

    def div(x, y):
        return np.divide(x, y, out=np.full_like(x, np.nan), where=y > 0)

    bases = []
    for k, N, S, M, Z, ref in [
        ("a", N0 + N1, S0 + S1, np.maximum(M0, M1), Z0 + Z1, 40000),
        ("i", N0, S0, M0, Z0, 13000),
        ("o", N1, S1, M1, Z1, 27000),
    ]:
        D = {}
        sold = N > 0
        ages = np.arange(t, -1, -1).astype("float32")
        D["first"] = np.where(sold.any(axis=1), t - sold.argmax(axis=1), -1)
        D["gap"] = np.where(sold.any(axis=1), sold[:, ::-1].argmax(axis=1), 9999)
        D["price_hi"] = hi = M.max(axis=1)
        D["price0"] = M[np.arange(len(ids)), np.minimum(t, np.maximum(0, t - D["gap"]))]
        D["pct"] = div(D["price0"], hi)
        D["maxever"] = N.max(axis=1)
        D["peak_age"] = t - N.argmax(axis=1)
        D["N"] = N.sum(axis=1)
        D["days"] = sold.sum(axis=1)
        D["mean_rate"] = D["N"] / (1 + D["days"])
        D["mean_price"] = div(S.sum(axis=1), D["N"])
        D["min_age"] = np.where(sold.any(axis=1), ages[sold.argmax(axis=1)], np.nan)
        D["new"] = D["first"] < 14
        # features per channel with clearance and launch signals
        for h in [1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 70, 126]:
            v = str(h)
            num = sums(N, h)
            amt = sums(S, h)
            D["n" + v] = num
            D["s" + v] = amt
            if h in (1, 3, 7, 14, 28, 70):
                price = div(amt, num)
                D["pr" + v] = price
                D["off" + v] = div(price, hi)
                daily = S[:, -h:] * np.clip(ref / np.maximum(Z[-h:], 1), 0.3, 2.4)
                D["norm" + v] = daily.sum(axis=1)
                D["rate" + v] = amt / (np.minimum(h - 1, np.maximum(0, D["first"])) + 1)
                if h > 1:
                    D["sh" + v] = div(num, Z[-h:].sum())
                    D["days" + v] = sold[:, -h:].sum(axis=1)
                    D["disc" + v] = div(price, M[:, -h:].max(axis=1))
                    D["peak" + v] = N[:, -h:].max(axis=1)
                    D["age" + v] = div((N[:, -h:] * ages[-h:]).sum(axis=1), num)
                    D["normage" + v] = div((daily * ages[-h:]).sum(axis=1), daily.sum(axis=1))
                    D["mstd" + v] = daily.std(axis=1) / (daily.mean(axis=1) + 0.01)
        for h in range(1, 8):
            D[f"c_{h}"] = N[:, -h]
            D[f"s_{h}"] = S[:, -h]
            D[f"m_{h}"] = M[:, -h]
        for h, v in [(1, 3), (1, 7), (3, 7), (3, 14), (7, 14), (7, 28), (14, 28), (7, 70)]:
            for feat, s in [("n", 1), ("norm", 0.03)]:
                D[f"{feat}ratio{h}_{v}"] = (D[feat + str(h)] + s) / (D[feat + str(v)] + s * v / h)
            D[f"prratio{h}_{v}"] = div(D["pr" + str(h)], D["pr" + str(v)])
        for h in [1, 2, 3, 4]:
            D[f"prev{h}"] = sums(S, (h + 1) * 7) - sums(S, h * 7)
        # count drop and most recent sales as evidence for stockouts
        D["prevgap"] = D["gap"] * D["n7"] / 7
        D["topday7"] = N[:, -7:][:, ::-1].argmax(axis=1)
        D["topday21"] = N[:, -21:][:, ::-1].argmax(axis=1)
        D["gappop"] = D["gap"] * D["n14"] / 14
        D["isold"] = D["n70"] / (D["N"] + 1)
        D["lastvswk"] = (D["n1"] + 1) / (N[:, -8] + 1)
        D["newstock"] = div(D["s7"], D["s28"])
        D["trend"] = (2 * D["n7"] - D["n14"]) / np.sqrt(1 + D["n14"])
        D["trend3"] = (7 * D["n3"] - 3 * D["n7"]) / np.sqrt(1 + D["n7"])
        if k in ["o", "i"]:
            bases.append(
                0.28 * D["norm3"] * 7 / 3
                + 0.46 * D["norm7"]
                + 0.2 * D["norm14"] / 2
                + 0.06 * D["norm28"] / 4
            )
        X.update({k + name: val for name, val in D.items()})
    for h in [1, 3, 7, 14, 28, 70]:
        X[f"share{h}"] = div(X[f"on{h}"], X[f"an{h}"])
        X[f"relprice{h}"] = div(X[f"opr{h}"], X[f"ipr{h}"])
    # Buyer populations and promotions
    lo, mi, hi = np.searchsorted(r["day"], [t - 13, t - 6, t + 1])
    ii = np.argsort(r["p"][lo:hi], kind="stable") + lo
    for w in [7, 14]:
        jj = ii if w == 14 else ii[ii >= mi]
        g = Group(r["p"][jj])
        co = r["cents"][jj]
        uu = r["u"][jj]
        D = {}
        D["nprice"] = g.nunique(co)
        D["nuser"] = g.nunique(uu)
        D["urep"] = g.cnt / D["nuser"]
        D["rnd"] = g.mean(co % 100 == 99)
        D["full"] = g.mean(co == np.repeat(g.max(co), g.cnt))
        D["pmin"] = g.min(co)
        D["pstd"] = g.std(co)
        for f in ["age", "Active", "zipn"]:
            a = u[f].to_numpy()[uu]
            D[f] = g.mean(a)
            D[f + "sd"] = g.std(a)
        for name, val in D.items():
            X[f"m{w}{name}"] = dense(len(ids), np.searchsorted(ids, g.id), val, np.nan)
    # sales of variants and product groups (from full DB, not the query set)
    for k in [
        "s_product_code",
        "s_department_no",
        "s_product_type_no",
        "s_prod_name",
        "s_section_no",
    ]:
        ind = keys(p[k].values[ids])
        d = {}

        def share(name, ind=ind):
            v = X[name]
            return (np.bincount(ind, weights=np.nan_to_num(v))[ind] - v).astype("float32")

        for a in ["as1", "as3", "as7", "as14", "as28", "os7", "is7"]:
            d[a] = share(a)
        d["n"] = np.bincount(ind)[ind]
        d["new"] = np.bincount(ind, weights=X["an70"] == X["an7"])[ind]
        d["tre"] = (d["as3"] + 0.02) / (d["as14"] + 0.08)
        d["r"] = (d["as7"] + 0.04) / (d["as28"] + 0.16)
        d["recent"] = (d["as1"] + 0.02) / (d["as7"] + 0.14)
        d["frac"] = (X["as7"] + 0.04) / (d["as7"] + X["as7"] + 0.08)
        if k == "s_product_code":
            d["fast"] = share("an7")
            d["relpr"] = div(X["apr7"], div(d["as7"], d["fast"]))
        X.update({k + name: val for name, val in d.items()})
    X["base_i"], X["base_o"] = bases
    x = pd.concat([pd.DataFrame(X, dtype="float32", index=ids), p.loc[ids]], axis=1)
    x["weekday"] = np.float32(t % 7)
    return x


def make_item(d, r, p, u, start, extra=True):
    panels = cube(r, len(p))
    last = (d.cut - start).days

    def f(t):
        return d.work / f"i{t}.parquet"

    for t in range(last, 24, -1):
        if (last - t) % 7 not in ([0, 3] if extra else [0]) or 0 < last - t < 7 or f(t).exists():
            continue
        x = item_feat(r, p, u, panels, t)
        if t < last:
            for k, (cnt, s, _) in zip(("i", "o"), panels):
                x["y" + k] = s[t + 1 : t + 8].sum(axis=0)[x.index]
                x["vol" + k] = np.float32(cnt[t + 1 : t + 8].sum() / 7)
        x["t"] = np.float32(t)
        x.to_parquet(f(t))
        if (last - t) % 35 == 0:
            log("article panel", t, x.shape)


def user_feat(r, p, u, t, order, ids, nprev):
    n = len(p)
    m = len(u)
    choose = np.zeros(m, bool)
    choose[ids] = True
    stop = np.searchsorted(r["day"], t + 1)
    ps = r["p"][:stop]
    ds = r["day"][:stop]
    ca = np.bincount(ps, minlength=n)
    recent = ds > t - 7
    cr = np.bincount(ps[recent], minlength=n)
    peaks = np.zeros(n, dtype="int32")
    np.maximum.at(peaks, ps, r["cents"][:stop])
    dayfirst = np.full(n, 999, dtype="int32")
    np.minimum.at(dayfirst, ps, ds)
    uu = r["u"][order]
    idx = order[choose[uu] & (r["day"][order] <= t)]
    j = r["u"][idx]
    a = r["p"][idx]
    age = t - r["day"][idx]
    g = Group(j)
    D = {}
    ch = r["channel"][idx]
    price = r["cents"][idx]
    full = peaks[a]
    frac = price / np.maximum(1, full)
    disc = 1 - frac
    odd = price % 100 != 99
    flags = {
        k: p["s_" + k].to_numpy(dtype="int32")[a]
        for k in [
            "index_group_no",
            "index_code",
            "product_code",
            "department_no",
            "product_type_no",
            "section_no",
            "colour_group_code",
            "perceived_colour_value_id",
            "garment_group_no",
        ]
    }
    isday = np.r_[True, age[1:] != age[:-1]]
    isday[g.s] = True
    agd = age[isday]
    gd = Group(j[isday])
    nd = np.diff(np.r_[np.flatnonzero(isday), len(j)])
    dd = np.flatnonzero(isday)
    spend = np.add.reduceat(price, dd)
    mixed = np.minimum.reduceat(ch, dd) != np.maximum.reduceat(ch, dd)
    chd = np.maximum.reduceat(ch, dd)
    gd.age(D, "a", agd)
    D["total"] = g.cnt
    gd.agg(D, "items", nd, "first last mean min max std")
    gd.agg(D, "basket", spend, "first last min max mean std")
    D["cv"] = D["basket_std"] / (1 + D["basket_mean"])
    D["lastz"] = (D["basket_last"] - D["basket_mean"]) / (1 + D["basket_mean"])
    D["actrate"] = gd.cnt / (D["afirst"] + 15)
    D["monthrate"] = gd.cnt / (np.minimum(nprev, D["afirst"] + 60) + 1)
    D["totrate"] = g.cnt / (D["afirst"] + 30)
    D["peakratio"] = D["items_last"] / (D["items_mean"] + 0.5)
    D["recent_weekend"] = (t - agd[gd.s]) % 7 < 2
    D["weekend"] = gd.mean((t - agd) % 7 < 2)
    D["mixed"] = gd.mean(mixed)
    D["mixedlast"] = mixed[gd.s]
    D["daychan"] = gd.mean(chd)
    D["daychan_last"] = chd[gd.s]
    for i in [2, 3, 4, 5, 6, 8, 11, 16, 24]:
        D[f"d{i}"] = gd.nth(agd, i)
    for i in [2, 3]:
        D[f"num{i}"] = gd.nth(nd, i)
        D[f"spend{i}"] = gd.nth(spend, i)
        D[f"chan{i}"] = gd.nth(chd, i)
    D["gap_recent"] = D["d2"] - D["alast"]
    D["gap_prev"] = D["d3"] - D["d2"]
    D["gapratio"] = D["gap_recent"] / (1 + D["agapmu"])
    D["gaptrend"] = D["gap_recent"] / (1 + D["gap_prev"])
    gap = np.diff(agd, prepend=0)
    gap[gd.s] = 0
    D["gapstd"] = gd.std(gap)
    for h in [1, 3, 7, 10, 14, 21, 28, 42, 56, 70, 91, 126, 180, 270]:
        D["act" + str(h)] = gd.sum(agd < h)
        D["cnt" + str(h)] = g.sum(age < h)
        if h in [7, 14, 28, 56, 91, 180]:
            incl = age < h
            D["spent" + str(h)] = g.sum(price * incl)
            D["dayrate" + str(h)] = gd.sum(agd < h) / (2 + np.minimum(h, D["afirst"]))
            D["storedays" + str(h)] = gd.sum((agd < h) & (chd == 0))
            D["ondays" + str(h)] = gd.sum((agd < h) & (chd == 1))
    D["actprop"] = D["act28"] / (D["act91"] + 0.1)
    for c in [0, 1]:
        D[f"gapch{c}"] = g.min(np.where(ch == c, age, 1000))
        D[f"firstch{c}"] = g.max(np.where(ch == c, age, -1))
        D[f"pch{c}"] = g.sum(ch == c)
        D[f"dch{c}"] = gd.sum(chd == c)
    for k, x in [
        ("chan", ch),
        ("cents", price),
        ("fraction", frac),
        ("list", full),
        ("iage", t - age - dayfirst[a]),
        ("pop", np.log(ca[a])),
        ("pop7", np.log1p(cr[a])),
        ("pid", a),
    ]:
        g.agg(D, k, x, "first last min max mean std")
    for k, x in [("article", a), ("cost", price), ("weekage", age // 7)] + list(flags.items())[:7]:
        num = g.nunique(x)
        D[k + "nu"] = num
        D[k + "prop"] = num / g.cnt
    D["odd"] = g.mean(odd)
    D["on_sale"] = g.mean(frac < 0.8)
    D["is_kids"] = g.mean(flags["index_group_no"] == 4)
    D["is_women"] = g.mean(flags["index_group_no"] == 1)
    D["shoprate"] = gd.cnt / (D["weekagenu"] + 1)
    D["effrate"] = D["weekagenu"] / (nprev + 14)
    D["rate91"] = D["act91"] / (gd.cnt + 0.01)
    # most recent basket and week, weighted mix of channels and coupon use
    for k, mask in [("wk", age < 7), ("day", np.repeat(age[g.s], g.cnt) == age)]:
        gg = Group(j[mask])
        A = {}
        for name, val in [
            ("chan", ch),
            ("cents", price),
            ("list", full),
            ("disc", disc),
            ("item", a),
            ("pop", np.log(ca[a])),
            ("pop7", np.log1p(cr[a])),
            ("iage", t - dayfirst[a]),
        ]:
            gg.agg(A, name, val[mask], "min max mean std")
        A["items"] = gg.cnt
        for name, val in [
            ("article", a),
            ("cents", price),
            ("discount", np.rint(disc * 100).astype("int32")),
        ] + list(flags.items()):
            vv = val[mask]
            A[name + "nu"] = gg.nunique(vv)
            A[name + "last"] = vv[gg.s]
        for name, val in [
            ("odd", odd),
            ("cents9", price % 10 == 9),
            ("discount10", abs(disc - 0.1) < 0.002),
            ("discount20", abs(disc - 0.2) < 0.002),
            ("discount25", abs(disc - 0.25) < 0.002),
            ("full", price == full),
            ("sale", disc > 0.30),
            ("new", t - dayfirst[a] < 7),
            ("kids", flags["index_group_no"] == 4),
            ("wm", flags["index_group_no"] == 1),
            ("black", flags["colour_group_code"] == 9),
        ]:
            A[name] = gg.mean(val[mask])
        A["dup"] = A["items"] - A["articlenu"]
        A["dupcode"] = A["articlenu"] - A["product_codenu"]
        A["prrel"] = A["cents_mean"] / (D["cents_mean"] + 1)
        A["chdelta"] = A["chan_mean"] - D["chan_mean"]
        D.update({k + name: val for name, val in A.items()})
    x = pd.DataFrame(D, index=g.id, dtype="float32")
    x = pd.concat(
        [x, u.loc[g.id].drop(columns=["customer_id", "postal_code"]).astype("float32")], axis=1
    )
    return x.reindex(ids)


def make_users(d, r, p, u, start):
    order = np.lexsort((r["p"], -r["day"], r["u"])).astype("int32")
    train = d.train("user-churn")
    last = (d.cut - start).days

    def f(t):
        return d.work / f"u{t}.parquet"

    for t in range(last, 30, -7):
        if f(t).exists():
            continue
        origin = start + pd.Timedelta(days=t)
        y = train.loc[train.timestamp == origin] if t < last else d.query("user-churn")
        ids = y.customer_id.to_numpy()
        x = user_feat(r, p, u, t, order, ids, t + 1)
        if t < last:
            x["y"] = y.churn.to_numpy()
        x["t"] = np.float32(t)
        x.to_parquet(f(t))
        if (last - t) % 35 == 0:
            log("user panel", t, x.shape)


def train_user(d, r, p):
    from neural import net
    from sequence import seqnet, series_hm

    files = sorted(d.work.glob("u*.parquet"), key=lambda f: int(f.stem[1:]))
    q = pd.read_parquet(files[-1]).drop(columns=["t"])
    x = pd.concat([pd.read_parquet(f) for f in files[:-1]])
    times = x.pop("t").values
    y = x.pop("y").values
    wt = np.exp((times - times.max()) * 0.0035)
    log("training churn", x.shape)
    mlp = net(x, q, y, epochs=9, wt=wt, drop=0.20, batch=8192, nmodels=4)[:, 0]
    tree = xgb(x, y, q, it=255, depth=7, lr=0.08, wt=wt, params={"max_bin": 96})
    panel = series_hm(r, p)
    t0 = np.full(len(q), (d.cut - pd.Timestamp("2019-09-07")).days, dtype="float32")
    g = seqnet(x, q, y, panel, times, t0, weights=wt)[:, 0]
    d.output("user-churn", 0.24 * mlp + 0.21 * tree + 0.55 * g, True)


def train_item(d):
    from neural import net

    files = sorted(
        [f for f in d.work.glob("i*.parquet") if int(f.stem[1:]) >= 60],
        key=lambda f: int(f.stem[1:]),
    )
    q = pd.read_parquet(files[-1]).drop(columns=["t"])
    x = pd.concat([pd.read_parquet(f) for f in files[:-1]])
    x.pop("t")
    vi = x.pop("voli").values
    vo = x.pop("volo").values
    si = x.pop("yi").values
    so = x.pop("yo").values
    typical = (vi > 4000) & (vi < 20000) & (vo < 45000)
    price = q.apr7.fillna(q.apr14).fillna(0.025).clip(0.01, 0.08).values
    pp = x.apr7.fillna(x.apr14).fillna(0.025).clip(0.01, 0.08).values
    scale = q.base_i.values + q.base_o.values
    bs = x.base_i.values + x.base_o.values
    # Train forecasters of market share as well as sales, on the log scale
    # relative to a multi-horizon estimate. The two labels give different
    # trade-offs between fitting promotions and forecasting base demand.
    log("training weekly sales", x.shape)
    out = []
    for i in [0, 1, 2]:
        y0 = (
            (si * 13000 / np.maximum(vi, 2000) + so * 27000 / np.maximum(vo, 15000))
            if i != 1
            else si + so
        )
        yt = np.log((y0 + pp) / (bs + pp))
        wt = (0.35 + 0.65 * typical) * ((bs + pp) / 0.3) ** 0.5
        if i == 0:
            x1 = x.loc[
                :,
                [
                    k
                    for k in x.columns
                    if k[0] in ("a", "s", "b", "r", "m")
                    or any(
                        r in k
                        for r in [
                            "rate",
                            "norm",
                            "pr",
                            "ratio",
                            "trend",
                            "tock",
                            "gap",
                            "s1",
                            "s3",
                            "s7",
                            "s14",
                            "s28",
                            "age",
                        ]
                    )
                ],
            ]
            x1 = x1.drop(columns=["weekday"], errors="ignore")
            pv = net(
                x1,
                q[x1.columns],
                yt,
                loss="smooth",
                epochs=10,
                wt=wt,
                drop=0.20,
                batch=4096,
                nmodels=3,
            )[:, 0]
            del x1
        else:
            pv = xgb(
                x,
                yt,
                q,
                False,
                it=240,
                depth=7,
                lr=0.08,
                wt=wt,
                params={"max_bin": 96, "colsample_bytree": 0.55},
                seed=i,
            )
        out.append(np.exp(pv) * (scale + price) - price)
        log("finished forecaster", i)
    # Conservative calibration for September (non-peak week).
    pred = (out[0] * 0.27 + out[1] * 0.30 + out[2] * 0.43) * 0.924
    pred = np.where(pred < price * 0.54, 0, pred)
    pred = np.where(pred < price * 3, 0.60 * price * np.rint(pred / price) + 0.40 * pred, pred)
    lookup = pd.Series(pred, index=q.index)
    d.output("item-sales", lookup.reindex(d.query("item-sales").article_id).fillna(0).to_numpy())


if __name__ == "__main__":
    d = Data("hm", "--val" in sys.argv)
    h = data(d)
    make_users(d, *h)
    make_item(d, *h)
    train_user(d, h[0], h[1])
    del h
    gc.collect()
    train_item(d)
