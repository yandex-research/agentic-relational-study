"""Book review processes. Features at quarterly and subquarterly origins."""

import gc
import sys

import numpy as np
import pandas as pd
import polars as pl
from common import Data, log, xgb
from groups import Group, dense, keys


def day(t):
    return (t - pd.Timestamp("2000-01-01")).days


def read_data(d):
    log("Reading reviews")
    prod = d.db("product").sort("product_id")
    pt = pl.col("title").fill_null("")
    pc = pl.col("category").list.get(1, null_on_oob=True).fill_null("")
    pb = pl.col("brand").fill_null("")
    P = prod.select(
        "price",
        pc.str.contains("&amp;").alias("cat_amp"),
        pc.str.replace_all("&amp;", "&").alias("cat"),
        pl.col("category").list.get(2, null_on_oob=True).alias("cat2"),
        pl.col("category").list.len().alias("catlen"),
        pb.alias("brand"),
        pb.str.starts_with("Visit").alias("apage"),
        pb.str.len_chars().alias("blen"),
        pt.str.len_chars().alias("tlen"),
        pl.col("description").str.len_chars().alias("dlen"),
        pt.str.contains("(?i)christmas|holiday|valentine|santa|halloween|new year").alias("hol"),
        pt.str.contains("(?i)edition|textbook|student|workbook").alias("edu"),
        pt.str.contains("(?i)novel|book [0-9]|series|thriller").alias("fic"),
        pt.str.contains("(?i)box|collection|set|vol\\.").alias("set"),
        pt.str.contains("(?i)large print|hardcover|paperback|audio").alias("fmt"),
        pt.str.extract(r"\b(20[01]\d)\b", 1).cast(pl.Float32).alias("tyear"),
        pt.str.contains(r"\(").alias("par"),
        pt.str.contains("&amp;").alias("amp"),
        pt.str.contains(r"[0-9]").alias("num"),
        pt.str.to_lowercase().str.replace_all("[^a-z0-9 ]", "").alias("title"),
    ).to_pandas()
    for k in ("cat", "cat2", "brand", "title", "price"):
        ki = keys(P[k])
        P[k + "freq"] = np.bincount(ki)[ki]
        if k not in ("price", "title"):
            P[k] = ki
    del P["title"]
    P = P.astype(np.float32)
    P["pricedec"] = np.round(P.price * 100) % 100
    P["pid"] = np.arange(len(P))
    c = d.db("customer").sort("customer_id")
    cn = pl.col("customer_name").fill_null("")
    U = (
        c.select(
            cn.str.len_chars().alias("name_len"),
            cn.str.count_matches(" ").alias("nspace"),
            cn.str.contains("Amazon Customer").alias("amazon"),
            cn.str.contains("Kindle Customer").alias("kindle"),
            cn.str.contains("(?i)book|read|review|liter|writer|author").alias("reader"),
            cn.str.contains("[0-9]").alias("digit"),
            cn.str.contains("[^a-zA-Z0-9 ]").alias("punct"),
            cn.str.contains("^[a-z]").alias("lower"),
            cn.str.contains("^[A-Z .]+$").alias("upper"),
            cn.str.contains("^[A-Z][a-z]+ [A-Z][a-z]+$").alias("realname"),
            pl.len().over("customer_name").alias("name_pop"),
        )
        .to_pandas()
        .astype("float32")
    )
    U["uid"] = np.arange(len(U))
    txt = pl.col("review_text").fill_null("")
    summ = pl.col("summary").fill_null("")
    base = d.work / "base.parquet"
    if not base.exists():
        # Process heavy text in streaming batches.
        t = (
            pl.scan_parquet(d.root / "db/review.parquet")
            .filter(pl.col("review_time") <= d.cut.to_pydatetime())
            .select(
                pl.col("customer_id").cast(pl.Int32).alias("u"),
                pl.col("product_id").cast(pl.Int32).alias("p"),
                (pl.col("review_time").dt.date() - pl.date(2000, 1, 1))
                .dt.total_days()
                .cast(pl.Int32)
                .alias("day"),
                pl.col("rating").cast(pl.Int8),
                pl.col("verified").cast(pl.Int8).alias("v"),
                txt.str.len_bytes().cast(pl.Int32).alias("len"),
                summ.str.len_bytes().cast(pl.Int32).alias("slen"),
                summ.str.contains("^(One Star|Two Stars|Three Stars|Four Stars|Five Stars)$")
                .cast(pl.Int8)
                .alias("stars"),
                txt.str.contains(
                    "(?i)free cop|honest review|netgalley|in exchange|advance(d)? (copy|reader)|\\barc\\b"
                )
                .cast(pl.Int8)
                .alias("arc"),
                txt.str.contains("(?i)kindle|e-?book|amazon|audiobook")
                .cast(pl.Int8)
                .alias("ebook"),
                txt.str.contains("(?i)christmas|gift|present for").cast(pl.Int8).alias("gift"),
                txt.str.contains("(?i)class|college|textbook|school").cast(pl.Int8).alias("school"),
                txt.str.contains("(?i)series|sequel|next book").cast(pl.Int8).alias("series"),
                txt.str.contains(r"(?i)\bi (love|like|enjoy|have|am|will|read|was)\b")
                .cast(pl.Int8)
                .alias("person"),
                txt.str.contains("!").cast(pl.Int8).alias("excl"),
                txt.str.contains("\\. *$").cast(pl.Int8).alias("dot"),
                txt.str.contains("[a-z]").cast(pl.Int8).alias("low"),
                txt.str.contains("^[A-Z]").cast(pl.Int8).alias("hi"),
                txt.str.contains("\\n").cast(pl.Int8).alias("multi"),
            )
        )
        t.sink_parquet(base)
    R = {s.name: s.to_numpy() for s in pl.read_parquet(base)}
    R["loglen"] = np.log1p(R["len"]).astype("float32")
    R["price"] = P.price.to_numpy()[R["p"]]
    R["logprice"] = np.log1p(R["price"])
    for k in ("brand", "cat", "brandfreq", "cat2"):
        R[k] = P[k].to_numpy(dtype="int32")[R["p"]]
    log("Prepared", len(R["p"]))
    return R, P, U


def relational(R, idx, t, n, m, entity):
    # degree, activity, rating and text statistics of the opposite endpoints
    other = "p" if entity == "u" else "u"
    k = R[other][idx]
    days = t - R["day"][idx]
    h = days < 91

    def cnt(ind, weights=None):
        return np.bincount(ind, weights, minlength=m).astype("float32")

    c = cnt(k)
    rec = cnt(k[h])
    cn = np.maximum(c, 1)
    age = np.zeros(m, np.int32)
    np.maximum.at(age, k, days)
    f = {
        "cnt": c,
        "fresh": rec,
        "age": age,
        "newshare": (rec + 0.5) / (c + 1),
        "logcnt": np.log1p(c),
        "avgscore": cnt(k, R["rating"][idx]) / cn,
        "verified": cnt(k, R["v"][idx]) / cn,
        "textlen": cnt(k, R["loglen"][idx]) / cn,
    }
    if other == "p":
        f["annual"] = cnt(k[days < 365])
        f["last4w"] = cnt(k[days < 28])
        f["isnew"] = (age < 90).astype("int8")
    else:
        f["score5"] = cnt(k, R["rating"][idx] == 5) / cn
        f["expert"] = (c > 30).astype("int8")
        f["once"] = (c == 1).astype("int8")
    return f


def history(R, order, t, n, other_n, entity, ids):
    idx = order[R["day"][order] <= t]
    j = R[entity][idx]
    b = relational(R, idx, t, n, other_n, entity)
    # Boolean screening only avoids computation on unrelated histories.
    if ids is not None:
        active = np.zeros(n, bool)
        active[ids] = True
        idx = idx[active[j]]
        j = R[entity][idx]
    g = Group(j)
    D = {}
    age = t - R["day"][idx]
    isuser = entity == "u"
    g.age(D, "", age)
    for i in [2, 3, 5, 10, 20, 50]:
        D[f"lag{i}"] = g.nth(age, i)
    unique_day = np.r_[True, age[1:] != age[:-1]]
    unique_day[g.s] = True
    gd = Group(j[unique_day])
    dayage = age[unique_day]
    for i in [2, 3, 4, 6, 11]:
        D[f"dlag{i}"] = gd.nth(dayage, i)
    D["dcount"] = g.cnt / D["days"]
    D["late2"] = D["last"] / (D["dlag2"] - D["last"] + 1)
    D["spanratio"] = (D["dlag2"] - D["last"] + 1) / (D["gapmu"] + 1)
    D["gaprate"] = D["last"] * D["n"] / (D["life"] + 5)
    for h in [
        1,
        3,
        7,
        14,
        21,
        28,
        42,
        60,
        78,
        91,
        105,
        119,
        150,
        182,
        224,
        273,
        364,
        455,
        546,
        728,
    ]:
        D["n" + str(h)] = g.sum(age < h)
        if h in [7, 28, 91, 182, 364]:
            D["d" + str(h)] = gd.sum(dayage < h)
    for h in [7, 28, 91, 182, 364]:
        D["r" + str(h)] = D["n" + str(h)] / (np.minimum(h, D["first"]) + 2)
        D["rd" + str(h)] = D["d" + str(h)] / (np.minimum(h, D["first"]) + 2)
    D["nseason"] = D["n455"] - D["n364"]
    D["rseason"] = D["nseason"] / (D["n364"] + 2)
    D["season2"] = g.sum((age >= 728) & (age < 819))
    D["ratio"] = (D["n91"] + 1) / (D["n182"] + 2)
    D["ratio28"] = (D["n28"] + 1) / (D["n91"] + 3)
    D["ratio7"] = (D["n7"] + 1) / (D["n28"] + 3)
    D["ratio365"] = (D["n91"] + 1) / (D["n364"] + 3)
    D["prev"] = D["n182"] - D["n91"]
    D["growth"] = (D["n28"] - D["n91"] * 28 / 91) / np.sqrt(D["n91"] + 1)
    D["growth_q"] = (2 * D["n91"] - D["n182"]) / np.sqrt(D["n182"] + 1)
    D["lognl"] = np.log1p(g.cnt) / np.log(D["first"] + 3)
    D["newday"] = gd.mean(dayage)
    D["season90"] = g.sum(((age % 365) > 274) & (age > 365))
    for k in [
        "v",
        "rating",
        "len",
        "loglen",
        "slen",
        "stars",
        "arc",
        "ebook",
        "gift",
        "school",
        "series",
        "person",
        "excl",
        "dot",
        "low",
        "hi",
        "multi",
    ]:
        a = R[k][idx]
        g.agg(
            D,
            k,
            a,
            "mean min max last std" if k in ["rating", "len", "loglen", "slen"] else "mean last",
        )
    D["fives"] = g.mean(R["rating"][idx] == 5)
    D["bad"] = g.mean(R["rating"][idx] <= 2)
    D["long"] = g.mean(R["len"][idx] > 500)
    D["short"] = g.mean(R["len"][idx] < 30)
    D["weekend"] = g.mean(age % 7 == ((t % 7) - 1) % 7) + g.mean(age % 7 == t % 7)
    if isuser:
        for k in ["price", "logprice", "brandfreq", "p"]:
            g.agg(D, k, R[k][idx], "mean std min max first last")
        D["lt"] = g.sum(R["price"][idx])
        D["ltday"] = D["lt"] / D["days"]
        for k in ["p", "brand", "cat", "cat2", "len"]:
            D["unique_" + k] = g.nunique(R[k][idx])
            D["ur_" + k] = D["unique_" + k] / g.cnt
        D["max_same_day"] = gd.max(np.diff(np.r_[np.flatnonzero(unique_day), len(age)]))
        D["mostrecent_count"] = np.diff(np.r_[np.flatnonzero(unique_day), len(age)])[gd.s]
        D["uid_relative"] = g.id / (D["p_min"] + 1000)
        D["uid_start"] = g.id / np.sqrt(D["p_min"] + 100)
        # Smooth joint ID-space statistics. Nearby books form acquisition cohorts.
        z = dense(n, g.id, D["p_min"], np.nan)
        # These cohort statistics are computed over history, never over query rows.
        if ids is not None:
            allix = order[R["day"][order] <= t]
            z[:] = np.inf
            np.minimum.at(z, R["u"][allix], R["p"][allix])
            z[np.isinf(z)] = np.nan
        for w in [15, 401]:
            mu = pd.Series(z).rolling(w, center=True, min_periods=1).min().to_numpy()[g.id]
            D["cohort" + str(w)] = D["p_min"] - mu
            D["cratio" + str(w)] = (D["p_min"] + 100) / (mu + 100)
        for r in [-1, 1, -2, 2]:
            D["neigh" + str(r)] = z[(g.id + r) % n] - D["p_min"]
        D["agelastproduct"] = b["age"][R["p"][idx[g.s]]] - D["last"]
        D["agemeanproduct"] = g.mean(b["age"][R["p"][idx]] - age)
    else:
        D["unique"] = g.nunique(R["u"][idx])
        D["dup"] = 1 - D["unique"] / g.cnt
        D["oldrel"] = g.mean(age / (np.repeat(D["first"], g.cnt) + 1))
        D["v5"] = g.mean((R["rating"][idx] == 5) & (R["v"][idx] == 1))
        g.agg(D, "uid", R["u"][idx], "min max mean std")
    # Activity and relational features over the most recent quarter
    for h in [91, 364] if isuser else [91, 28]:
        mask = age < h
        ig = idx[mask]
        gg = Group(j[mask])
        which = np.searchsorted(g.id, gg.id)
        DD = {}
        gg.age(DD, "", age[mask])
        for k in [
            "v",
            "rating",
            "loglen",
            "slen",
            "stars",
            "arc",
            "gift",
            "series",
            "ebook",
            "school",
        ] + (["price", "logprice"] if isuser else []):
            a = R[k][ig]
            gg.agg(
                DD, k, a, "mean" if k not in ("price", "rating", "loglen") else "mean min max std"
            )
        if isuser:
            DD["tprice"] = gg.sum(R["price"][ig])
            DD["priceclip"] = gg.sum(np.minimum(100, R["price"][ig]))
            DD["repeated"] = gg.cnt / DD["days"]
            DD["pcat"] = gg.nunique(R["cat"][ig])
            DD["pbrand"] = gg.nunique(R["brand"][ig])
            DD["plen"] = gg.nunique(R["len"][ig])
            DD["pshare"] = DD["tprice"] / (D["lt"][which] + 1)
            DD["same_b"] = 1 - DD["pbrand"] / gg.cnt
            DD["ageprod"] = gg.mean(b["age"][R["p"][ig]] - age[mask])
        if h == 91:
            k = R["p" if isuser else "u"][ig]
            for name, val in b.items():
                gg.agg(
                    DD,
                    "r_" + name,
                    val[k],
                    ("mean last max min" if isuser else "mean")
                    if name in ["cnt", "fresh", "age", "avgscore", "verified"]
                    else "mean",
                )
        for k, val in DD.items():
            D["q" + str(h) + "_" + k] = dense(len(g.id), which, val, np.nan)
    if isuser:
        for name, val in b.items():
            if name in ["age", "logcnt", "avgscore", "verified", "textlen", "isnew", "cnt"]:
                g.agg(D, "all_" + name, val[R["p"][idx]], "mean")
        for h in [28, 60, 182, 273]:
            D["lt" + str(h)] = g.sum(R["price"][idx] * (age < h))
    X = pd.DataFrame(D, index=g.id, dtype="float32")
    return X


def snapshot(R, P, U, order, origin, entity, ids):
    meta = P if entity == "p" else U
    t = day(origin)
    x = history(R, order, t, len(meta), len(P if entity == "u" else U), entity, ids)
    if entity == "p":
        # co-movement across same-author and same-category books, including cold starts
        x = x.reindex(meta.index)
        for grp in ["brand", "cat", "cat2"]:
            ind = P[grp].values.astype(int)
            size = np.bincount(ind)

            def agg(v, ind=ind):
                return np.bincount(ind, weights=np.nan_to_num(v))[ind]

            other = {}
            for name in [
                "n",
                "n28",
                "n91",
                "n182",
                "n364",
                "nseason",
                "rating_mean",
                "v_mean",
                "loglen_mean",
                "gift_mean",
                "stars_mean",
            ]:
                v = x[name].values
                other[name] = agg(v) - np.nan_to_num(v)
            live = agg(x.n.values > 0) - x.n.notna().values
            other["live"] = live
            other["liveshare"] = live / size[ind]
            other["count"] = size[ind]
            other["new"] = agg(x["first"].values < 91)
            other["share"] = (other["n91"] + 3) / (other["n364"] + 10)
            other["trend"] = (other["n28"] + 1) / (other["n91"] + 3)
            other["season"] = (other["nseason"] + 1) / (other["n364"] + 4)
            other["act"] = (other["n91"] + 1) / (live + 1)
            other["pp"] = agg(meta.price) / (size[ind])
            for k in ["rating_mean", "v_mean", "loglen_mean", "gift_mean", "stars_mean"]:
                other[k] /= live + 1
            if grp == "brand":
                other["mn"] = x["first"].groupby(ind).transform("min").to_numpy()
                other["mx"] = x["n91"].groupby(ind).transform("max").to_numpy()
                other["distinct"] = agg(x["n91"].values > 0)
            x = pd.concat(
                [x, pd.DataFrame(other, index=x.index, dtype="float32").add_prefix(grp + "_")],
                axis=1,
            )
    x = x.reindex(ids)
    x = pd.concat([x, meta.loc[ids].astype("float32")], axis=1)
    x["season"] = np.float32((origin.dayofyear % 365) / 365)
    x["sin"] = np.sin(x.season * 2 * np.pi)
    x["cos"] = np.cos(x.season * 2 * np.pi)
    x["time"] = np.float32(t)
    return x


def make_features(d, entity, task, data):
    R, P, U = data
    n = len(P if entity == "p" else U)
    # Include additional examples for the high-variance item sales forecast.
    origins = sorted(pd.to_datetime(d.train(task).timestamp.unique()).tolist())[
        -(11 if entity == "u" else 12) :
    ]
    if entity == "p":
        origins = sorted(
            origins + [z - pd.Timedelta(days=shift) for z in origins for shift in [45]]
        )
    dates = origins + [d.cut]
    order = np.lexsort((R["p" if entity == "u" else "u"], -R["day"], R[entity])).astype("int32")
    if entity == "u":
        from readers import more

        by_product = np.lexsort((R["u"], R["p"])).astype("int32")
    else:
        from trajectories import panel
    for i, origin in enumerate(reversed(dates)):
        f = d.work / f"{entity}{origin.date()}.parquet"
        if f.exists():
            continue
        log("snapshot", entity, origin)
        if origin != d.cut:
            assert origin + pd.Timedelta(days=91) <= d.cut
            t = day(origin)
            de = R["day"] - t
            mask = (de > 0) & (de <= 91)
            nr = np.bincount(R[entity][mask], minlength=n)
            prev = np.bincount(R[entity][(de <= 0) & (de > -91)], minlength=n)
            ids = np.flatnonzero((prev > 0) | (nr > 0) if entity == "p" else prev > 0)
            yy = np.bincount(R[entity][mask], weights=R["price"][mask], minlength=n)
        else:
            # Score the entire catalogue. For customers, no cross-row statistics
            # use this filter; cohort features are based on all historical users.
            ids = np.arange(n)
        x = snapshot(R, P, U, order, origin, entity, ids)
        if entity == "u":
            from cohort import user_cohort

            x = pd.concat([x, user_cohort(R, len(U), len(P), day(origin), ids)], axis=1)
        if origin != d.cut:
            x["Y"] = yy[ids]
            x["N"] = nr[ids]
        x.to_parquet(f)
        del x
        gc.collect()
        if entity == "u":
            add = more(R, P, U, day(origin), ids, by_product, order).add_prefix("exp_")
        else:
            add = panel(R, day(origin), order, ids)
        add.to_parquet(f.parent / ("extra" + f.name))
        del add
        gc.collect()
    return origins


def user_model(d):
    from neural import interpolate, net

    files = sorted(d.work.glob("u2*.parquet"))
    q = pd.read_parquet(files[-1])
    x = pd.concat([pd.read_parquet(f) for f in files[:-1]])
    y = (x.pop("N").values == 0).astype("int32")
    z = x.pop("Y").values
    # Only run expensive inference for the requested keys; their feature vectors
    # were already computed from the entire frozen database.
    a = d.query("user-churn").customer_id.to_numpy()
    b = d.query("user-ltv").customer_id.to_numpy()
    q = q.loc[np.union1d(a, b)]
    log("training reader distribution", x.shape)
    thr = np.array(
        [
            0,
            2,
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
            18,
            20,
            22,
            25,
            28,
            32,
            36,
            41,
            46,
            52,
            60,
            70,
            80,
            95,
            115,
            140,
            170,
            205,
            250,
            315,
            390,
            500,
            630,
            800,
            1020,
            1300,
            1650,
            2100,
            2600,
            3300,
            4200,
        ]
    )
    labels = (z[:, None] > thr[None, :]).astype("float32")
    labels[:, 0] = 1 - y
    wx = np.clip((x.q91_priceclip.values / 12 + 0.5) ** 0.23, 1, 6)
    cols = [k for k in x if k not in ["time", "season", "cos", "sin"]]
    v = net(x[cols], q[cols], labels, epochs=11, wt=wx, batch=8192, lr=0.003, nmodels=4)
    log("training reader churn")
    wt = np.exp((x.time.values - x.time.max()) * 0.0013)

    def extra(f):
        return pd.read_parquet(f.parent / ("extra" + f.name))

    xf = pd.concat([x, pd.concat([extra(f) for f in files[:-1]])], axis=1)
    qf = pd.concat([q, extra(files[-1]).loc[q.index]], axis=1)
    c = xgb(xf, y, qf, it=260, depth=7, lr=0.07, wt=wt)
    del xf, qf
    gc.collect()
    churn = 0.50 * c + 0.50 * (1 - v[:, 0])
    d.output("user-churn", pd.Series(churn, index=q.index).loc[a], True)
    # The median is determined both by P(churn) and the shape of the positive tail.
    ratio = np.clip((1 - c) / (v[:, 0] + 0.0001), 0.5, 2)
    dist = interpolate(v * (0.952 * ratio**0.45)[:, None], thr)

    def baseline(x):
        return (
            x.q91_priceclip * 0.48
            + x.q364_priceclip * 0.072
            + 0.22 * x.n91 * 13
            + 0.03 * x.n364 * 13
        ).values

    a0 = baseline(x)
    b0 = baseline(q)
    g = 10
    yy = np.log((g + z) / (g + a0))
    w = wt * (a0 + g) ** 0.4
    w = w / w.mean()
    log("training reader ltv")
    pv = xgb(x, yy, q, False, it=260, depth=7, lr=0.08, wt=w)
    value = np.maximum((b0 + g) * np.exp(pv) - g, 0)
    pred = np.where(dist > 0, (0.54 * dist + 0.46 * value) * 0.96, 0)
    d.output("user-ltv", pd.Series(pred, index=q.index).loc[b])


def cold_model(d, files, prod):
    from books import book_text, extend

    book = book_text(d)
    R = pl.read_parquet(d.work / "base.parquet", columns=["day", "p"]).sort("day")
    p = R["p"].to_numpy()
    time = R["day"].to_numpy()

    def frame(i):
        x = pd.read_parquet(i)
        s = x.loc[x.n.isna()]
        ids = s.index
        t = day(pd.Timestamp(i.stem[1:]))
        l, h = np.searchsorted(time, [t - 90, t + 1])
        v = prod[["price", "brand"]].copy()
        v["n"] = np.bincount(p[:h], minlength=len(v))
        v["n91"] = np.bincount(p[l:h], minlength=len(v))
        a = extend(v, book).iloc[:, 4:]
        return pd.concat([s, a.loc[ids]], axis=1)

    x = pd.concat([frame(i) for i in files[-2::-2]])
    z = x.pop("N").values
    x.pop("Y")
    q = frame(files[-1])
    cols = [k for k in x if x[k].notna().mean() > 0.02]
    x = x[cols]
    q = q[cols]
    log("training new release model", x.shape)
    u = xgb(x, np.log(z), q, False, it=340, depth=7, lr=0.08)
    v = xgb(x, np.log(z), q, False, it=340, depth=7, lr=0.08, loss="reg:squarederror", seed=11)
    return pd.Series(np.exp(u * 0.64 + v * 0.36), index=q.index)


def book_base(x):
    return (
        1
        + 0.88 * (x.n28 * 0.72 + x.n91 * 0.40 + x.n182 * 0.09 + x.n364 * 0.035).fillna(0).to_numpy()
    )


def item_model(d, prod):
    from neural import interpolate, net

    files = sorted(d.work.glob("p2*.parquet"))
    cold = cold_model(d, files, prod)
    gc.collect()

    def load(f, cl):
        a = pd.read_parquet(f)
        return a.loc[(a.n91 > 0) if cl else (a.N > 0)].copy()

    q0 = pd.read_parquet(files[-1])

    def plus(f):
        return pd.read_parquet(f.parent / ("extra" + f.name))

    def extended(f, cl):
        a = pd.read_parquet(f)
        sel = (a.n91 > 0) if cl else (a.N > 0)
        b = pd.concat([a.loc[sel], plus(f).loc[sel]], axis=1)
        b["normy"] = b.N / max(a.N.sum(), 200000) * 910000
        return b

    for cl in [True, False]:
        task = "item-churn" if cl else "item-ltv"
        q = q0.loc[d.query(task).product_id]
        x = pd.concat([load(f, cl) for f in files[:-1]])
        n = x.pop("N").values
        x.pop("Y")
        log("training", task, x.shape)
        wt = np.exp((x.time.values - x.time.max()) * 0.0010)
        cols = [
            k
            for k in x
            if k not in ("time", "pid", "brand", "cat2") and not k.startswith(("cat_n", "cat2_n"))
        ]
        if cl:
            u = xgb(x, n == 0, q, it=250, depth=7, lr=0.07, wt=wt)
            v = net(x[cols], q[cols], (n == 0), epochs=5, wt=wt, batch=8192, nmodels=3)[:, 0]
            del x
            gc.collect()
            x = pd.concat([extended(f, True) for f in files[-2::-2]])
            nz = x.pop("N").values
            x.pop("Y")
            x.pop("normy")
            w = np.exp((x.time.values - x.time.max()) * 0.0010)
            qf = pd.concat([q, plus(files[-1]).loc[q.index]], axis=1)
            r = xgb(x, nz == 0, qf, it=240, depth=7, lr=0.07, wt=w)
            d.output(task, 0.43 * u + 0.22 * v + 0.35 * r, True)
        else:
            a = book_base(x)
            b = book_base(q)
            w = wt * a**0.55
            w = w / w.mean()
            pv = xgb(x, np.log(n / a), q, False, it=300, depth=7, lr=0.07, wt=w)
            direct = (np.exp(pv) * b).clip(1)
            th = np.r_[np.arange(1, 21), np.round(np.geomspace(22, 4000, 44))] - 0.5
            target = (n[:, None] > th).astype("float32")
            v = net(x[cols], q[cols], target, epochs=11, wt=wt * a**0.3, batch=8192, nmodels=3)
            dist = interpolate(v, th).clip(1)
            del x
            gc.collect()
            x = pd.concat([extended(f, False) for f in files[-2::-2]])
            counts = x.pop("N").values
            x.pop("Y")
            norm = x.pop("normy").values
            qf = pd.concat([q, plus(files[-1]).loc[q.index]], axis=1)
            wt = np.exp((x.time.values - x.time.max()) * 0.0010)
            traj = []
            for i in [0, 1]:
                if i == 0:
                    raw = counts
                    base = book_base(x)
                    b = book_base(q)
                else:
                    raw = norm
                    base = 1 + x.pnl_ref.fillna(0).to_numpy()
                    b = 1 + qf.pnl_ref.fillna(0).to_numpy()
                yy = np.log(raw / base)
                w = wt * base**0.55
                w = w / w.mean()
                pv = xgb(x, yy, qf, False, it=300, depth=7, lr=0.07, wt=w)
                traj.append((np.exp(pv) * b).clip(1))
            # Different calibration for new releases and the back catalogue:
            # the latter is sensitive to secular changes in review volume.
            cn = np.where(
                q.n.isna(),
                0.85 * 1.13 * cold.reindex(q.index).values + 0.15 * 1.32 * dist,
                (0.22 * direct + 0.30 * dist + 0.25 * traj[0] + 0.23 * traj[1]) * 0.86,
            )
            d.output(task, np.rint(cn).clip(1) * q.price.values)
        del x, q
        gc.collect()


if __name__ == "__main__":
    d = Data("amazon", "--val" in sys.argv)
    data = read_data(d)
    make_features(d, "u", "user-churn", data)
    make_features(d, "p", "item-churn", data)
    prod = data[1]
    del data
    gc.collect()
    user_model(d)
    gc.collect()
    item_model(d, prod)
