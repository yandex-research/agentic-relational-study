"""Retail demand. Rolling, channel-aware forecasts of unit volume and
selling price. Separate customer histories including basket/discount signals."""

import gc
import json

import numpy as np
import pandas as pd
import polars as pl
from common import DEV, TD, Data, cat, lgb, log, score

C = pl.col
T0 = pd.Timestamp("2019-09-07")
PRICE = 5900


def data(db):
    user = (
        db.scan("customer")
        .sort("customer_id")
        .collect()
        .select(
            C("customer_id").cast(pl.Int32).alias("u"),
            C("age").cast(pl.Float32),
            C("FN").fill_null(0).alias("fn"),
            C("Active").fill_null(0).alias("active"),
            C("club_member_status").cast(pl.Categorical).to_physical().alias("club"),
            C("fashion_news_frequency").cast(pl.Categorical).to_physical().alias("news"),
            C("postal_code").cast(pl.Categorical).to_physical().alias("zip"),
            pl.len().over("postal_code").alias("zsize"),
        )
    )
    cols = [
        "article_id",
        "product_code",
        "prod_name",
        "product_type_no",
        "product_group_name",
        "graphical_appearance_no",
        "colour_group_code",
        "perceived_colour_value_id",
        "perceived_colour_master_id",
        "department_no",
        "index_code",
        "index_group_no",
        "section_no",
        "garment_group_no",
    ]
    names = [
        "a",
        "style",
        "brand",
        "kind",
        "group",
        "graphic",
        "colour",
        "value",
        "master",
        "dept",
        "index",
        "indexg",
        "section",
        "garment",
    ]
    art = db.scan("article").sort("article_id").collect()
    art = art.select(
        [
            (C(k).rank("dense").cast(pl.Int32) if art.schema[k] == pl.String else C(k).cast(pl.Int32)).alias(
                name
            )
            for k, name in zip(cols, names)
        ]
        + [
            C("detail_desc").str.len_chars().alias("desclen"),
            C("prod_name").str.len_chars().alias("namelen"),
            C("prod_name").str.count_matches(r"\d").alias("namedigits"),
            C("detail_desc").str.contains("(?i)cotton").alias("cotton"),
            C("detail_desc").str.contains("(?i)wool|warm|padded").alias("warm"),
            C("prod_name").str.contains("(?i)pack").alias("pack"),
        ]
    )
    art = art.with_columns(
        [
            pl.len().over(k).alias("count_" + k)
            for k in ["style", "brand", "kind", "colour", "dept", "section"]
        ]
        + [(C("a") - C("a").min().over("style")).alias("variant")]
    )
    df = (
        db.scan("transactions", "t_dat")
        .select(
            C("article_id").cast(pl.Int32).alias("a"),
            C("customer_id").cast(pl.Int32).alias("u"),
            (C("price") * PRICE).round(2).cast(pl.Float32).alias("p"),
            (C("sales_channel_id") - 1).cast(pl.Int8).alias("on"),
            (C("t_dat") - pl.lit(T0)).dt.total_days().cast(pl.Int32).alias("d"),
        )
        .drop_nulls()
        .collect()
    )
    df = df.sort(["d", "u", "a", "p", "on"])
    log("loaded", df.shape)
    return user, art, df


def bc(x, n, w=None):
    return np.bincount(x, w, minlength=n).astype("f")


def mx(x, n, v):
    b = np.full(n, -1, "f")
    np.maximum.at(b, x, v)
    return b


def payday(t):
    # typical Swedish monthly payday is the 25th, preceding weekday if weekend
    today = T0 + TD(days=int(t))
    dt = today.replace(day=25)
    dt -= TD(days=max(0, dt.dayofweek - 4))
    d = (dt - today).days
    return d


class Retail:
    def __init__(self, users, art, df):
        self.n = len(art)
        self.art = art.to_pandas()
        self.days = int(df["d"].max()) + 1
        self.a = df["a"].to_numpy()
        self.u = df["u"].to_numpy()
        self.day = df["d"].to_numpy()
        self.ch = df["on"].to_numpy()
        self.pr = df["p"].to_numpy()
        d, a, u = self.day, self.a, self.u
        n = self.n
        r = self.days
        key = d * n + a

        def grid(v):
            return bc(key, n * r, v).reshape(r, n)

        q = grid(None)
        s = grid(self.pr)
        o = grid(self.ch)
        self.q = q
        self.s = s
        self.o = o
        uid = users["age"].to_numpy()[u]
        uid = np.where(np.isfinite(uid), uid, 35.0)
        self.hi = mx(key, n * r, self.pr).reshape(r, n).clip(0)
        self.lo = -mx(key, n * r, -self.pr / 1e4).reshape(r, n) * 1e4
        same = np.r_[False, (u[1:] == u[:-1]) & (d[1:] == d[:-1]) & (a[1:] == a[:-1])]
        # per-transaction basket and user activity context
        basket = df.select(pl.len().over("u", "d").cast(pl.Float32)).to_series().to_numpy()
        seen = df.select(C("d").is_first_distinct().over("u").cast(pl.Float32)).to_series().to_numpy()
        self.daily = {
            "age": grid(uid),
            "onlineamt": grid(self.pr * self.ch),
            "regular": grid((np.rint(self.pr * 10) % 100) == 99),
            "repeat": grid(same),
            "basket": grid(np.log1p(basket)),
            "club": grid(users["active"].to_numpy()[u]),
            "unique": grid(seen),
        }
        self.first = np.full(n, r, dtype="i")
        np.minimum.at(self.first, a, d)
        self.groups = {
            c: pd.factorize(self.art[c])[0].astype("i")
            for c in [
                "style",
                "brand",
                "kind",
                "group",
                "section",
                "dept",
                "colour",
                "master",
                "garment",
                "graphic",
            ]
        }
        self.normqty = np.zeros_like(q)
        self.normon = np.zeros_like(q)
        # Bring daily volumes to the same traffic scale (robust to weekday and campaigns)
        for g, v in [(o, self.normon), (q - o, self.normqty)]:
            v[:] = g * (20000 / np.maximum(g.sum(1, keepdims=True), 1000))
        log("daily grids ready")

    def features(self, t):
        q = self.q
        s = self.s
        on = self.o
        # old dormant articles get a zero sales median
        ids = np.where(q[max(0, t - 62) : t + 1].sum(0) > 0)[0]
        x = {k: v.values[ids] for k, v in self.art.items()}
        nr = len(ids)
        x["pay"] = np.full(nr, payday(t))
        x["payweek"] = np.full(nr, 0 < payday(t) <= 7)
        x["release"] = t - self.first[ids]
        x["age"] = np.minimum(60, x["release"])

        def hist(v, w=56):
            return np.ascontiguousarray(v[max(t + 1 - w, 0) : t + 1][::-1][:, ids].T)

        Q = hist(q, 112)
        S = hist(s, 112)
        O = hist(on, 112)
        B = Q - O
        P = S / Q.clip(1)
        X = hist(self.hi)
        Y = hist(self.lo)
        N = hist(self.normon)
        M = hist(self.normqty)
        x["maxprice"] = self.hi[: t + 1, ids].max(0)
        x["minprice"] = self.lo[: t + 1, ids].min(0)
        x["avgprice"] = s[: t + 1, ids].sum(0) / q[: t + 1, ids].sum(0).clip(1)
        x["qty"] = q[: t + 1, ids].sum(0)
        x["all"] = s[: t + 1, ids].sum(0)
        x["online"] = on[: t + 1, ids].sum(0) / x["qty"].clip(1)
        x["last"] = (Q > 0).argmax(1)
        x["lastprice"] = P[np.arange(nr), x["last"]]
        x["lastpfrac"] = x["lastprice"] / x["maxprice"].clip(1)
        x["lastN"] = (O > 0).argmax(1)
        x["lastB"] = (B > 0).argmax(1)
        for j in range(14):
            x["s" + str(j)] = S[:, j]
            x["n" + str(j)] = Q[:, j]
            x["on" + str(j)] = O[:, j]
            x["pr" + str(j)] = P[:, j]
            x["off" + str(j)] = B[:, j]
            if j < 7:
                x["onN" + str(j)] = N[:, j]
                x["offN" + str(j)] = M[:, j]
                x["priceRatio" + str(j)] = P[:, j] / x["maxprice"].clip(1)
        for j in range(1, 9):
            l = slice(7 * j, 7 * (j + 1))
            wk = str(j)
            x["lagQ" + wk] = Q[:, l].sum(1)
            x["lagO" + wk] = O[:, l].sum(1)
            x["lagS" + wk] = S[:, l].sum(1)
            x["lagP" + wk] = x["lagS" + wk] / x["lagQ" + wk].clip(1)
        for w in [2, 3, 4, 5, 7, 10, 14, 21, 28, 42, 56, 84]:
            j = str(w)
            ql = Q[:, :w]
            vl = S[:, :w]
            ol = O[:, :w]
            bl = B[:, :w]
            x["Q" + j] = num = ql.sum(1)
            x["O" + j] = ol.sum(1)
            x["B" + j] = bl.sum(1)
            x["S" + j] = amt = vl.sum(1)
            x["P" + j] = pr = amt / num.clip(1)
            x["pct" + j] = x["O" + j] / num.clip(1)
            x["disc" + j] = pr / x["maxprice"].clip(1)
            x["day" + j] = (ql > 0).sum(1)
            if w not in [3, 7, 14, 28, 56]:
                continue
            x["peak" + j] = ql.max(1)
            x["bottom" + j] = ql.min(1)
            x["median" + j] = np.median(ql, 1)
            x["sd" + j] = ql.std(1)
            x["trad" + j] = (bl > 0).sum(1)
            x["web" + j] = (ol > 0).sum(1)
            x["peakON" + j] = ol.max(1)
            x["peakB" + j] = bl.max(1)
            x["pmax" + j] = X[:, :w].max(1)
            x["pmin" + j] = Y[:, :w].min(1)
            x["discday" + j] = pr / x["pmax" + j].clip(1)
            x["frac" + j] = num / np.minimum(w, x["release"] + 1)
            x["onNorm" + j] = N[:, :w].sum(1)
            x["storeNorm" + j] = M[:, :w].sum(1)
            x["relstd" + j] = ql.std(1) / (num / w + 0.5)
            x["peakday" + j] = ql.argmax(1)
            x["ratio" + j] = ql.max(1) / num.clip(1)
            x["center" + j] = (ql * np.arange(ql.shape[1], dtype="f")).sum(1) / num.clip(1)
            if w <= 28:
                for name, mat in self.daily.items():
                    x[name + j] = hist(mat, w).sum(1) / num.clip(1)
                x["onlinep" + j] = x["onlineamt" + j] / x["pct" + j].clip(0.0001)
                x["offlinep" + j] = (amt - x["onlineamt" + j] * num) / (num - x["O" + j]).clip(1)
                x["opratio" + j] = x["onlinep" + j] / pr.clip(1)
            if w <= 14:
                for prefix, mat in [("w", O), ("b", B)]:
                    v = mat[:, :w]
                    sm = v.sum(1)
                    x[prefix + "mid" + j] = np.median(v, 1)
                    x[prefix + "sd" + j] = v.std(1)
                    x[prefix + "cen" + j] = (v * np.arange(v.shape[1])).sum(1) / (sm + 0.1)
                    x[prefix + "med" + j] = np.median(v, 1)
        for k in ["Q", "O", "B", "S", "P"]:
            for i, j in [(2, 7), (3, 7), (3, 14), (7, 14), (7, 28), (14, 28), (7, 56)]:
                x[f"tr_{k}{i}_{j}"] = (x[k + str(i)] + 0.3) / (x[k + str(j)] + 0.3)
        for h in [1.4, 3.8, 9, 23]:
            w = np.exp(-np.arange(Q.shape[1], dtype="f") / h)
            w /= w.sum()
            for k, mat in [("q", Q), ("s", S), ("o", O), ("b", B)]:
                x[k + "exp" + str(h)] = (mat * w).sum(1) * 7
        x["pTrend"] = x["P7"] / x["lagP1"].clip(1)
        x["pD"] = x["P3"] / x["P14"].clip(1)
        x["newness"] = np.minimum(x["release"], 42) / 42
        x["run"] = np.where(Q[:, :14].min(1) > 0, 14, (Q[:, :14] == 0).argmax(1))
        x["selloff"] = np.maximum(x["n0"], x["n1"]) / (x["peak14"] + 0.1)
        x["pbase"] = (x["S3"] + x["S7"] + x["S28"] * 0.2 + x["lastprice"] * 2) / (
            x["Q3"] + x["Q7"] + x["Q28"] * 0.2 + 2
        )
        # Recent weighted sales, split by channel. Upscale new arrivals a little.
        for k in ("q", "s"):
            x["smooth" + k] = (
                x[k + "exp3.8"] * 0.55
                + x[k + "exp1.4"] * 0.14
                + x[k + "exp9"] * 0.16
                + x[k.upper() + "7"] * 0.15
            )
        x["unit"] = x["smooths"] / (x["smoothq"] + 0.001)
        x["norm"] = (x["onNorm7"] + x["storeNorm7"]) / (x["Q7"] + 0.1)
        x["adj"] = x["smoothq"] * (1 + np.maximum(0, (6 - x["release"])) / 13)
        # Aggregated substitute/product/category dynamics
        for name, c in self.groups.items():
            g = c[ids]
            m = g.max() + 1

            def group(v):
                return bc(g, m, v)[g]

            pre = "grp_" + name
            cur = group(x["Q7"])
            prev = group(x["lagQ1"])
            v28 = group(x["Q28"])
            sales = group(x["S7"])
            x[pre + "rel"] = (cur + 4) / (prev + 4)
            x[pre + "rel28"] = (cur + 6) / (v28 + 20)
            x[pre + "p"] = sales / cur.clip(1)
            x[pre + "new"] = group(x["Q7"] * (x["release"] < 14)) / (1 + cur)
            if name in ["style", "brand", "kind", "dept", "colour", "section"]:
                x[pre + "q"] = cur
                x[pre + "online"] = group(x["O7"]) / cur.clip(1)
                x[pre + "share"] = x["Q7"] / cur.clip(1)
                x[pre + "growth"] = (group(x["Q3"]) + 5) / (cur + 10)
                x[pre + "disc"] = x[pre + "p"] * prev / (group(x["lagS1"]) + 10)
                x[pre + "sales"] = sales
                x[pre + "rels"] = x["P7"] / x[pre + "p"].clip(1)
                x[pre + "active"] = group(x["Q7"] > 0)
                x[pre + "recent"] = group(x["Q3"] > 0)
                x[pre + "nratio"] = (x["Q7"] + 0.5) / (x["lagQ1"] + 0.5) / x[pre + "rel"]
                x[pre + "other"] = cur - x["Q7"]
        # product cohort: a high product code usually indicates a newer design
        x["prodage"] = x["style"] / (1 + t / 400)
        return x, ids


def item_data(db, user, art, df):
    d = Retail(user, art, df)
    stop = d.days - 1
    targets = []
    days = []
    files = []
    for i, offset in enumerate(
        sorted(set(list(range(7, stop - 27, 5)) + list(range(7, 151, 7))), reverse=True) + [0]
    ):
        t = stop - offset
        x, ids = d.features(t)
        arr = np.stack([a.astype("f") for a in x.values()], axis=0).T
        if offset:
            f = db.cache / f"i{offset}.npy"
            np.save(f, arr)
            files.append(f.name)
            targets.append(d.s[t + 1 : t + 8, ids].sum(0))
            days.append(np.full(len(ids), offset, "f"))
        else:
            np.save(db.cache / "iz.npy", arr)
            np.save(db.cache / "iid.npy", ids)
        if i % 10 == 0:
            log("sales", t, arr.shape)
    np.save(db.cache / "iy.npy", np.concatenate(targets))
    np.save(db.cache / "id.npy", np.concatenate(days))
    (db.cache / "items.json").write_text(json.dumps((files, list(x))))


def train_item(db):
    task = "item-sales"
    tv = db.y(task)
    query = db.query(task).article_id.values
    files, names = json.loads((db.cache / "items.json").read_text())
    ids = np.load(db.cache / "iid.npy")
    y = np.load(db.cache / "iy.npy")
    days = np.load(db.cache / "id.npy")
    z = np.load(db.cache / "iz.npy")
    x = np.concatenate([np.load(db.cache / f, mmap_mode="r") for f in files])
    log(task, x.shape, z.shape)

    def out(a):
        r = np.zeros(105542)
        r[ids] = np.maximum(a, 0) / PRICE
        return r[query]

    def ev(a, label):
        score(task, tv, out(a), label)

    def get(k):
        j = names.index(k)
        return x[:, j], z[:, j]

    px, pz = get("pbase")
    px = px.clip(4)
    pz = pz.clip(4)
    bx, bz = get("adj")
    ev(pz * bz, "level")
    ev(get("S7")[1], "lastweek")
    # Log residual L1, anchored at recent run rate
    ly = np.log(0.62 + y / px)
    ref = np.log(0.62 + bx)
    rz = np.log(0.62 + bz)
    w = np.minimum(4, np.sqrt(px / 160) * (0.7 + np.power(bx + 0.5, 0.27))) * np.minimum(1, 1.3 - days / 490)
    w /= w.mean()

    def model(d, lr, n, seed, loss="MAE", res=1.0, weights=w):
        p = cat(
            x,
            ly - res * ref,
            z,
            False,
            n=n,
            d=d,
            lr=lr,
            w=weights,
            seed=seed,
            gpu=True,
            loss=loss,
            l2=4,
            border_count=96,
            imp=names if seed == 0 else False,
        )
        p = pz * (np.exp(p + res * rz) - 0.62)
        ev(p, "cat" + str(seed))
        return p

    p1 = model(7, 0.085, 690, 0)
    p2 = model(7, 0.072, 750, 1, loss="RMSE", res=0.96, weights=w**0.6)
    p3 = model(6, 0.083, 690, 2, loss="RMSE")
    p5 = lgb(
        x, ly - ref, z, False, n=375, lr=0.069, w=w, mcs=160, leaves=45, ff=0.57, lambda_l2=2, max_bin=96
    )
    p5 = pz * (np.exp(p5 + rz) - 0.62)
    ev(p5, "lgb")
    prob = cat(x, y > 0, z, n=400, lr=0.10, d=6, gpu=True, border_count=96)
    base = np.average([p1, p2, p3, p5], 0, weights=[0.12, 0.23, 0.26, 0.39])
    ev(base, "mix")
    from retail_net import sales_nn

    mu, md, pn, nn = sales_nn(db, x, y, z, names, days, ev, num=3)
    base = 0.68 * base + 0.14 * mu + 0.18 * md
    base = np.where(0.54 * prob + 0.46 * pn > 0.5, np.maximum(base, 0.62 * pz), 0.0)
    ev(base, "nonzero")
    import torch

    from demand import sales_cnn

    retail = Retail(*data(db))
    deep = []
    for i in [0, 1]:
        deep.append(sales_cnn(db, x, y, z, names, days, retail, ev, seed=23 + i, relative=i == 1))
        gc.collect()
        torch.cuda.empty_cache()
    db.emit(task, out(0.5 * base + 0.5 * np.mean(deep, axis=0)))


def baskets(u, a, t):
    n = len(a)
    d = t["d"].to_numpy()
    key = d * n + t["a"].to_numpy()
    m = d.max() + 1
    mxp = mx(key, m * n, t["p"].to_numpy()).reshape(m, n)
    maxima = np.maximum.accumulate(mxp, axis=0).ravel()[key]
    del mxp
    t = t.with_columns(
        pl.Series("rr", np.minimum(t["p"].to_numpy() / maxima.clip(0.1), 1)),
        ((C("p") * 10).round(0).cast(pl.Int32) % 100 == 99).alias("ending"),
        ((C("p") * 10).round(0).cast(pl.Int32) % 10 == 9).alias("end9"),
        C("a").is_first_distinct().over("u").alias("unew"),
    )
    more = ["style", "kind", "indexg", "section", "colour", "graphic", "dept", "count_style", "namelen"]
    t = t.with_columns([pl.Series(k, a[k].to_numpy()[t["a"].to_numpy()]) for k in more])
    b = t.group_by("u", "d").agg(
        pl.len().cast(pl.Float32).alias("qty"),
        C("p").sum().alias("spend"),
        C("p").min().alias("cheap"),
        C("p").max().alias("pricy"),
        C("p").mean().alias("price"),
        C("p").n_unique().alias("prices"),
        C("unew").mean().alias("new"),
        C("on").mean().alias("channel"),
        C("on").sum().alias("online"),
        C("rr").mean().alias("full"),
        C("rr").min().alias("minfull"),
        C("ending").mean().alias("regular"),
        C("end9").mean().alias("normal"),
        (C("rr") < 0.91).mean().alias("sale"),
        ((C("rr") - 0.9).abs() < 0.002).mean().alias("ten"),
        ((C("rr") - 0.8).abs() < 0.002).mean().alias("twenty"),
        C("a").n_unique().alias("items"),
        (C("indexg") == 1).mean().alias("ladies"),
        (C("indexg") == 2).mean().alias("young"),
        (C("indexg") == 4).mean().alias("kids"),
        C("indexg").n_unique().alias("ngroup"),
        C("section").n_unique().alias("nsection"),
        C("a").mean().alias("meanid"),
        C("style").n_unique().alias("nstyle"),
        C("kind").n_unique().alias("types"),
        C("colour").n_unique().alias("ncolour"),
    )
    b = b.sort(["u", "d"]).with_columns(
        (C("d") - C("d").shift(1).over("u")).alias("gap"),
        (C("d") % 7 < 2).alias("weekend"),
        (C("qty") - C("online")).alias("store"),
        (C("qty") - C("items")).alias("dupes"),
        (C("qty") == 1).alias("single"),
        (C("nstyle") / C("qty")).alias("styleuniq"),
        (C("items") / C("qty")).alias("uniq"),
        (C("types") / C("qty")).alias("diversity"),
    )
    b = b.with_columns(
        (C("gap") <= 7).fill_null(False).alias("again"), (C("gap") <= 2).fill_null(False).alias("quick")
    )
    b = b.sort(["d", "u"])
    log("basket days", len(b))
    return t, b


def usrframe(user, art, df, b, t):
    ds = df["d"].to_numpy()
    d = b["d"].to_numpy()
    n = len(user)
    m = len(art)
    end = np.searchsorted(ds, t, "right")
    start = np.searchsorted(ds, t - 7, "right")
    left = np.searchsorted(ds, t - 28, "right")
    cur = df.slice(start, end - start)
    ids = np.unique(cur["u"].to_numpy())
    ix = np.full(n, -1, "i")
    ix[ids] = np.arange(len(ids))
    right = np.searchsorted(d, t, "right")
    u = b["u"].to_numpy()[:right]
    bh = b[:right]
    totaldays = bc(u, n)
    prdays = bc(u[d[:right] <= t - 7], n)
    sums = bc(u, n, bh["spend"].to_numpy())
    qty = bc(u, n, bh["qty"].to_numpy())
    online = bc(u, n, bh["online"].to_numpy())
    h = bh.filter(pl.Series(ix[u] >= 0)).with_columns((t - C("d")).alias("ago"))
    pieces = [user[ids].to_pandas().set_index("u")]
    static = pieces[0]
    static["dayofmonth"] = (T0 + TD(days=int(t))).day
    static["pay"] = payday(t)
    static["thist"] = t

    def add(f, e, k=""):
        pieces.append(f.group_by("u").agg(e).to_pandas().set_index("u").add_prefix(k))

    prev = h.filter(C("ago") >= 7)
    latest = h.filter(C("ago") < 7)
    core = ["qty", "spend", "items", "online", "store", "dupes", "again", "quick"]
    cols = [
        "spend",
        "qty",
        "items",
        "online",
        "store",
        "dupes",
        "price",
        "cheap",
        "pricy",
        "channel",
        "full",
        "regular",
        "sale",
        "gap",
        "new",
        "types",
        "nstyle",
        "ncolour",
        "nsection",
        "diversity",
        "styleuniq",
        "uniq",
        "meanid",
    ]

    def history(f, k):
        e = [
            pl.len().alias("days"),
            C("ago").max().alias("old"),
            C("ago").min().alias("last"),
            C("ago").mean().alias("avgago"),
            C("ago").median().alias("midago"),
            C("ago").std().alias("sdago"),
            (C("ago") // 7).n_unique().alias("weeks"),
            (C("ago") // 28).n_unique().alias("months"),
            (C("ago") % 7).n_unique().alias("dows"),
            (C("online") > 0).sum().alias("webdays"),
            (C("store") > 0).sum().alias("storedays"),
            C("ago").filter(C("store") > 0).min().alias("laststore"),
            C("ago").filter(C("online") > 0).min().alias("lastweb"),
            C("ago").filter(C("online") > 0).max().alias("firstweb"),
            C("ago").filter(C("again")).min().alias("lastagain"),
            C("ago").filter(C("quick")).min().alias("lastquick"),
            C("gap").median().alias("medgap"),
            C("spend").median().alias("medamt"),
            *[C(c).sum().alias(c + "tot") for c in core],
            *[
                C(c).mean().alias(c + "avg")
                for c in cols + ["ten", "twenty", "single", "weekend", "kids", "young", "ladies", "normal"]
            ],
            *[C(c).last().alias(c + "last") for c in cols],
            *[C(c).std().alias(c + "sd") for c in ["spend", "qty", "channel", "price", "full", "gap"]],
            *[C(c).max().alias(c + "max") for c in ["spend", "qty", "gap", "price"]],
            C("gap").min().alias("mingap"),
        ]
        if k == "p":
            e.extend(
                [C("ago").get(-j, null_on_oob=True).alias("ago" + str(j)) for j in [2, 3, 4, 6, 9, 13, 20]]
            )
        add(f, e, k)

    history(prev, "p")
    history(latest, "c")
    for w in [14, 21, 35, 63, 98, 182]:
        add(
            prev.filter(C("ago") < w),
            [
                pl.len().alias("days"),
                C("ago").max().alias("first"),
                (C("ago") // 7).n_unique().alias("weeks"),
                C("channel").mean().alias("onlinepct"),
                C("spend").mean().alias("amt"),
                C("price").mean().alias("pr"),
                *[C(k).sum().alias(k) for k in core],
            ],
            "w" + str(w) + "_",
        )
    add(
        h,
        [
            C("gap").median().alias("medgap"),
            C("gap").last().alias("lastgap"),
            C("gap").mean().alias("avggap"),
            C("gap").std().alias("stdgap"),
            C("d").n_unique().alias("allvisits"),
            C("qty").sum().alias("allitems"),
            C("spend").sum().alias("allamt"),
            C("ago").max().alias("oldest"),
            C("channel").mean().alias("onlinefrac"),
            C("full").mean().alias("avgfull"),
            C("dupes").sum().alias("dups"),
            C("quick").sum().alias("quick"),
            C("again").sum().alias("repeat"),
            *[(-C("ago") / w).exp().sum().alias("dec" + str(w)) for w in [2, 7, 30, 90]],
            *[((-C("ago") / w).exp() * C("qty")).sum().alias("dq" + str(w)) for w in [7, 30, 90]],
            *[((C("ago") // 7) == j).sum().alias("lag" + str(j)) for j in range(1, 10)],
        ],
    )
    add(
        latest,
        [
            C(k).last().alias("last" + k)
            for k in [
                "normal",
                "ten",
                "twenty",
                "single",
                "kids",
                "minfull",
                "prices",
                "ladies",
                "young",
                "ngroup",
            ]
        ]
        + [
            C("gap").first().alias("firstgap"),
            (C("spend") % 100).mean().alias("rnd"),
            (C("spend") % 10).last().alias("mod"),
            (C("spend") % 100).last().alias("mod100"),
        ],
    )
    # Compare basket composition to the population buying those articles.
    a = cur["a"].to_numpy()
    buyers = cur["u"].to_numpy()
    rating = prdays[buyers]
    ages = user["age"].to_numpy()[buyers]
    num = bc(a, m)
    denom = num.clip(1)
    hist = df["a"].to_numpy()
    meanp = bc(a, m, cur["p"].to_numpy()) / denom
    mxp = mx(a, m, cur["p"].to_numpy())
    long = bc(hist[:end], m)
    med = bc(hist[left:end], m)
    artfeatures = {
        "pop": num,
        "qty": med,
        "long": long,
        "trend": num / (med + 3),
        "newness": med / (long + 1),
        "itemprice": meanp,
        "onshare": bc(a, m, cur["on"].to_numpy()) / denom,
        "newuser": bc(a, m, rating == 0) / denom,
        "loyal": bc(a, m, np.log1p(rating)) / denom,
        "repeatbuyer": bc(a, m, rating > 8) / denom,
        "itemage": bc(a, m, np.nan_to_num(ages, nan=35)) / denom,
        "itemdisc": bc(a, m, cur["rr"].to_numpy()) / denom,
    }
    cur = cur.with_columns(
        [pl.Series(k, v[a]) for k, v in artfeatures.items()]
        + [
            pl.Series("relprice", cur["p"].to_numpy() / meanp[a].clip(1)),
            pl.Series("relmax", cur["p"].to_numpy() / mxp[a].clip(1)),
            pl.Series("agediff", np.abs(ages - artfeatures["itemage"][a])),
        ]
    )
    ecs = [
        "pop",
        "newness",
        "long",
        "trend",
        "onshare",
        "loyal",
        "newuser",
        "repeatbuyer",
        "itemage",
        "agediff",
        "relmax",
        "itemdisc",
        "relprice",
        "itemprice",
        "a",
        "rr",
        "p",
    ]
    add(
        cur,
        [
            C(v).n_unique().alias("n" + v)
            for v in ["a", "p", "style", "kind", "section", "indexg", "colour", "dept", "graphic"]
        ]
        + [
            C("p").median().alias("medprice"),
            C("p").std().alias("sdprice"),
            C("rr").std().alias("sdratio"),
            C("on").mean().alias("web"),
            C("unew").mean().alias("unew"),
            C("count_style").mean().alias("colors"),
            C("namelen").mean().alias("nl"),
            C("dept").max().alias("md"),
            C("kind").min().alias("mk"),
            C("section").min().alias("ms"),
            C("indexg").max().alias("mi"),
            *[fn(v).alias(v + str(j)) for j, fn in enumerate([pl.mean, pl.min, pl.max]) for v in ecs],
        ],
        "item_",
    )
    z = pd.concat(pieces, axis=1).astype("f")
    extra = {}
    for c in cols:
        extra["rel" + c] = z["c" + c + "avg"] / (z["p" + c + "avg"] + 0.2)
    for k in ("qty", "spend"):
        extra[k + "rate"] = z["p" + k + "tot"] / (z.pold + 5)
        extra[k + "wk"] = z["p" + k + "tot"] / z.pweeks
    for w in (14, 35, 63, 98):
        for k in ("qty", "spend", "days", "weeks"):
            extra[f"growth{k}{w}"] = z[f"w{w}_" + k] / (
                z["p" + k + ("tot" if k in ["qty", "spend"] else "")] + 0.5
            )
    extra.update(
        first=z.plast - z.cold,
        ret=z.pdays / (z.pold + 7),
        rate=z.allvisits / (z.oldest + 14),
        perwk=z.pdays / z.pweeks,
        pm=z.pdays / z.pmonths,
        reg=z.pweeks / (z.pold + 7),
        rel=z.plast / (z.pold + 1),
        relgap=z.firstgap / (z.pmedgap + 2),
        disp=z.stdgap / (z.avggap + 1),
        val=z.allamt / (z.oldest + 16),
        freq=z.allitems / (z.oldest + 16),
        alacrity=(z.repeat + 0.5) / (z.allvisits + 1),
        quickly=(z.quick + 0.5) / (z.allvisits + 1),
        qpq=z.pquicktot / z.pdays,
        qp=z.pagaintot / z.pdays,
        habit=z.pdays / (z.pold - z.plast + 30),
        months=z.pmonths / (1 + z.pold / 30),
        atr=z.clast + z.firstgap,
        mono=z.item_na / z.cqtytot,
        styled=z.item_nstyle / z.cqtytot,
        npr=z.item_np / z.cqtytot,
        recent=z.cspendtot / z.allamt,
        same=z.cqtytot - z.item_na,
        paid=z.cspendtot / z.cqtytot,
        ratio=z.cqtytot / z.allitems,
        pf=z.pwebdays / z.pdays,
        f=z.cwebdays / z.cdays,
        ziplog=np.log1p(z.zsize),
    )
    # Local demographics and purchasing excluding self, default zip is one large group.
    zipid = user["zip"].to_numpy()
    j = zipid[ids]
    ng = int(zipid.max()) + 1
    denom = (z.zsize.to_numpy() - 1).clip(1)
    for key, v in [
        ("shop", totaldays),
        ("active", (totaldays > 0).astype("f")),
        ("current", (ix >= 0).astype("f")),
        ("money", sums),
        ("on", online),
        ("qty", qty),
        ("age", np.nan_to_num(user["age"].to_numpy(), nan=35)),
    ]:
        extra["area" + key] = (bc(zipid, ng, v)[j] - v[ids]) / denom
    extra["aon"] = extra["areaon"] / (extra["areaqty"] + 0.1)
    z = (
        pd.concat([z, pd.DataFrame(extra, index=z.index)], axis=1)
        .astype("f")
        .replace([np.inf, -np.inf], np.nan)
    )
    return z


def user_data(db, user, art, df):
    from returns import signals

    t, b = baskets(user, art, df)
    stop = int(t["d"].max())
    da = t["d"].to_numpy()
    us = t["u"].to_numpy()
    targets = []
    days = []
    files = []
    for offset, extra in signals(user, art, t, b):
        day = stop - offset
        z = usrframe(user, art, t, b, day)
        assert extra.index.equals(z.index)
        np.save(db.cache / f"r{offset}.npy", extra.to_numpy())
        if offset:
            future = us[np.searchsorted(da, day, "right") : np.searchsorted(da, day + 7, "right")]
            targets.append(~np.isin(z.index.to_numpy(), future))
            days.append(np.full(len(z), offset, "f"))
            f = db.cache / f"u{offset}.npy"
            np.save(f, z.to_numpy())
            files.append(f.name)
        else:
            np.save(db.cache / "uz.npy", z.to_numpy())
            np.save(db.cache / "uid.npy", z.index.to_numpy())
        if offset % 35 == 0:
            log("users", day, z.shape)
    np.save(db.cache / "uy.npy", np.concatenate(targets))
    np.save(db.cache / "ud.npy", np.concatenate(days))
    (db.cache / "users.json").write_text(json.dumps((files, list(z))))


def train_user(db):
    task = "user-churn"
    tv = db.y(task)
    query = db.query(task).customer_id.values
    files, names = json.loads((db.cache / "users.json").read_text())
    ids = np.load(db.cache / "uid.npy")
    y = np.load(db.cache / "uy.npy")
    days = np.load(db.cache / "ud.npy")
    z = np.load(db.cache / "uz.npy")
    x = np.concatenate([np.load(db.cache / f, mmap_mode="r") for f in files])
    log(task, x.shape, z.shape)
    ii = pd.Index(ids).get_indexer(query)

    def ev(p, name):
        score(task, tv, p[ii], name)

    w = np.exp(-days / 170)
    w /= w.mean()
    p1 = cat(x, y, z, n=800, lr=0.08, d=7, gpu=True, imp=names, border_count=96)
    ev(p1, "cat1")
    p2 = cat(x, y, z, n=690, lr=0.085, d=8, seed=8, gpu=True, w=w, l2=5, border_count=96)
    ev(p2, "cat2")
    p3 = lgb(
        x, y.astype("f"), z, n=350, lr=0.073, w=w**0.6, mcs=300, leaves=51, ff=0.62, lambda_l2=3, max_bin=96
    )
    ev(p3, "lgb")
    reference = p1 * 0.36 + p2 * 0.25 + p3 * 0.39
    ev(reference, "base")
    # Estimate two related quantities: unconditional churn and the
    # within-week ranking (approximately balance class frequencies between
    # weeks so varying sales volumes don't dominate the training loss).
    extra = np.concatenate([np.load(db.cache / ("r" + f[1:]), mmap_mode="r") for f in files])
    full = np.asfortranarray(np.column_stack([x, extra]))
    test = np.column_stack([z, np.load(db.cache / "r0.npy")])
    del x, extra
    normal = cat(full, y, test, n=660, d=7, lr=0.083, seed=5, gpu=True, border_count=96)
    ev(normal, "repurchase")
    drop = [names.index(k) for k in ("thist", "pay", "dayofmonth")]
    full, test = np.delete(full, drop, axis=1), np.delete(test, drop, axis=1)
    idx = (days // 7).astype(int)
    r = (np.bincount(idx, ~y) / np.maximum(1, np.bincount(idx)))[idx].clip(0.01, 0.99)
    adj = np.where(y, 0.8 / (1 - r), 0.2 / r) ** 0.9
    balanced = cat(
        full, y, test, n=660, d=7, lr=0.083, seed=5, gpu=True, border_count=96, w=adj / adj.mean()
    )
    ev(balanced, "conditional")
    blend = 0.40 * reference + 0.35 * normal + 0.25 * balanced
    db.emit(task, blend[ii])


def main():
    db = Data("hm")

    def need(path):
        return not (DEV and (db.cache / path).exists())

    if need("items.json") or need("users.json") or need("r0.npy"):
        args = data(db)
        if need("items.json"):
            item_data(db, *args)
            gc.collect()
        if need("users.json") or need("r0.npy"):
            user_data(db, *args)
            gc.collect()
        del args
    train_item(db)
    gc.collect()
    train_user(db)
    if not DEV:
        for f in db.cache.glob("*"):
            f.unlink()


if __name__ == "__main__":
    main()
