"""Avito: daily rolling-origin samples with a 4-day horizon. Features at
impression, session, day, ad, user and IP levels."""

import gc

import numpy as np
import pandas as pd
import polars as pl
from common import DEV, Data, cat, log, pfn, score
from scipy.special import expit, logit

C = pl.col
DAY = 86400
T0 = pd.Timestamp("2015-04-25")


def sec(t):
    return int((t - T0).total_seconds())


def datecol(c):
    return ((C(c) - pl.lit(T0)).dt.total_seconds()).cast(pl.Int32).alias("ts")


def timing():
    return [((C("ts") - 1) // DAY).alias("day"), (C("ts") % DAY / 3600).alias("hr")]


def prep(db):
    ui = db.scan("UserInfo").collect().rename({"UserID": "u"})
    cols = ui.columns[1:]
    ui = ui.with_columns([pl.len().over(c).alias(c + "Freq") for c in cols]).sort("u")
    a = db.scan("AdsInfo").collect()
    ads = (
        a.filter(C("IsContext") == 1)
        .drop(["IsContext", "LocationID"])
        .rename({"AdID": "ad", "CategoryID": "cat"})
    )
    ads = ads.with_columns(
        C("Price").median().over("cat").alias("catprice"),
        pl.len().over("cat").alias("catn"),
        pl.len().over("Title").alias("nname"),
        C("Title").str.len_chars().alias("tlen"),
        C("Title").str.count_matches(r"\d").alias("nums"),
        C("Title").str.count_matches(" ").alias("twords"),
        C("Title").str.count_matches("[A-Za-z]").alias("eng"),
        C("Title").str.count_matches("[A-ZА-Я]").alias("upper"),
        C("Title").str.count_matches("[^a-zA-Zа-яА-Я0-9 ]").alias("special"),
        C("Title").str.to_lowercase().str.split(" ").list.first().alias("prefix"),
    )
    ads = ads.with_columns(
        (C("Price") / (C("catprice") + 1)).alias("pr"),
        pl.len().over("prefix").alias("nprefix"),
        (C("Price") % 100).alias("round"),
    ).sort("ad")
    a = a.select(
        C("AdID").alias("ad"),
        C("LocationID").cast(pl.Int32).alias("loc"),
        C("CategoryID").alias("cate"),
        C("Price").cast(pl.Float32).alias("price"),
        C("Title").str.len_chars().alias("tlen"),
    )
    s = (
        db.scan("SearchInfo", "SearchDate")
        .select(
            datecol("SearchDate"),
            C("SearchID").alias("sid"),
            C("UserID").alias("u"),
            C("CategoryID").alias("cate"),
            C("LocationID").alias("loc"),
            C("IPID").alias("ip"),
            C("IsUserLoggedOn").alias("logged"),
            C("SearchQuery").is_not_null().cast(pl.Float32).alias("query"),
            C("SearchQuery").str.len_chars().alias("qlen"),
            C("SearchQuery").hash(0).alias("qid"),
        )
        .collect()
        .with_columns(timing())
    )
    st = (
        db.scan("SearchStream", "SearchDate")
        .select(
            datecol("SearchDate"),
            C("SearchID").alias("sid"),
            C("AdID").alias("ad"),
            C("Position").alias("pos"),
            C("ObjectType").alias("ob"),
            C("HistCTR").alias("hc"),
            C("IsClick").cast(pl.Int32).alias("click"),
        )
        .collect()
    )
    ctr = st.filter(C("ob") == 3).join(s.drop("ts"), on="sid", how="left").sort(["ts", "sid", "pos"])
    ctr = ctr.with_columns(
        (C("pos") == 1).cast(pl.Float32).alias("top"),
        (C("hc") == 0).cast(pl.Float32).alias("zhc"),
        C("hc").clip(0, 0.1).alias("bhc"),
        (C("day") % 7 < 2).cast(pl.Float32).alias("wkend"),
    )
    data = st.group_by("sid").agg(
        C("click").sum().alias("click"),
        C("click").count().alias("imp"),
        C("hc").sum().alias("hcs"),
        C("hc").max().alias("hcm"),
        C("hc").min().alias("hci"),
        C("hc").mean().alias("hca"),
        (C("ob") == 1).sum().alias("organic"),
        (C("ob") == 2).sum().alias("promoted"),
        C("click").filter(C("pos") == 1).sum().alias("click1"),
        C("click").filter(C("pos") == 7).sum().alias("click7"),
        (C("pos") == 1).sum().alias("i1"),
        (C("pos") == 7).sum().alias("i7"),
    )
    s = (
        s.drop_nulls("u")
        .join(data, on="sid", how="left")
        .with_columns(C("click", "imp", "hcs", "organic", "promoted").fill_null(0))
    )
    v = (
        db.scan("VisitStream", "ViewDate")
        .select(datecol("ViewDate"), C("UserID").alias("u"), C("AdID").alias("ad"), C("IPID").alias("ip"))
        .drop_nulls("u")
        .collect()
        .join(a, on="ad", how="left")
        .with_columns(timing())
    )
    ph = (
        db.scan("PhoneRequestsStream", "PhoneRequestDate")
        .select(
            datecol("PhoneRequestDate"), C("UserID").alias("u"), C("AdID").alias("ad"), C("IPID").alias("ip")
        )
        .drop_nulls("u")
        .collect()
        .with_columns(timing())
    )

    def sessions(df):
        df = df.sort(["u", "ts"])
        df = df.with_columns(C("ts").diff().over("u").alias("gap"))
        return df.with_columns(
            (C("gap") > 1800).fill_null(True).cum_sum().over("u").alias("sess"),
            C("ts").diff().over(["u", "day"]).clip(0, 600).alias("etime"),
            (C("day") % 7 < 2).cast(pl.Float32).alias("wkend"),
        )

    return ui, ads, sessions(v), sessions(s), ph, ctr


def ad_features(ads, ctr, t):
    a = ctr.filter(C("ts") <= t).with_columns(((t - C("ts")) / DAY).alias("lag"))
    nday = t / DAY

    def aggregate(a, k):
        e = [
            pl.len().alias("n"),
            C("u").n_unique().alias("people"),
            C("day").n_unique().alias("days"),
            C("hc").mean().alias("hc"),
            C("hc").max().alias("maxhc"),
            C("hc").median().alias("medhc"),
            C("hc").std().alias("sdhc"),
            C("click").mean().alias("ctr"),
            C("click").sum().alias("clicks"),
            C("top").mean().alias("top"),
            C("lag").mean().alias("lag"),
            C("lag").max().alias("start"),
            C("loc").n_unique().alias("locs"),
            C("zhc").mean().alias("zero"),
        ]
        if k == 0:
            e.extend(
                [
                    C("lag").min().alias("last"),
                    C("lag").std().alias("spread"),
                    C("wkend").mean().alias("weekend"),
                    C("query").mean().alias("query"),
                    C("qid").n_unique().alias("nquery"),
                    C("cate").n_unique().alias("ncate"),
                    C("hr").mean().alias("hr"),
                    C("hr").std().alias("sdhr"),
                    C("logged").mean().alias("logged"),
                    C("hr").min().alias("minhr"),
                    C("hr").max().alias("maxhr"),
                    C("hc").n_unique().alias("nhc"),
                    C("hc").last().alias("lhc"),
                    C("hc").min().alias("minhc"),
                    C("click").sum().truediv((pl.len() + 100)).alias("bctr"),
                    C("lag").filter(C("click") == 1).min().alias("lastc"),
                    C("u").filter(C("click") == 1).n_unique().alias("clickers"),
                    C("hc").filter(C("pos") == 1).mean().alias("hctop"),
                    C("hc").filter(C("pos") == 7).mean().alias("hcbot"),
                    C("loc").value_counts().struct.field("count").max().alias("n_maxloc"),
                    C("u").value_counts().struct.field("count").max().alias("n_maxu"),
                ]
            )
            for i in [1, 3, 7]:
                e.append((-C("lag") / i).exp().sum().alias("decay" + str(i)))
        day = min(k or nday, nday)
        z = (
            a.group_by("ad")
            .agg(e)
            .with_columns(
                (C("n") / day).alias("daily"),
                (C("n") / C("days")).alias("actday"),
                (C("n") / C("people")).alias("fromsame"),
                (C("people") / day).alias("pdaily"),
                (C("n") / (C("start") + 0.6)).alias("rate"),
                (C("people") / (C("start") + 0.6)).alias("urate"),
                (C("locs") / C("n")).alias("geo"),
                (C("start") / day).alias("coverage"),
                ((C("clicks") + 0.36) / (C("n") + 60)).alias("sm"),
                (C("lag") / day).alias("relage"),
            )
        )
        z = z.with_columns((C("sm") + (1 / (C("rate") * 4 + 10))).alias("prior"))
        return z.to_pandas().set_index("ad").add_suffix(str(k))

    pieces = [aggregate(a, 0)]
    for k in (1, 2, 4, 7):
        pieces.append(aggregate(a.filter(C("lag") < k), k))
    for k in range(1, 10):
        pieces.append(
            a.filter((C("lag") >= k - 1) & (C("lag") < k))
            .group_by("ad")
            .len()
            .to_pandas()
            .set_index("ad")
            .add_prefix("lag" + str(k))
        )
    daily = a.group_by("ad", "day").agg(
        pl.len().alias("shows"),
        C("u").n_unique().alias("ppl"),
        C("hc").mean().alias("hist"),
        C("click").sum().alias("click"),
    )
    pieces.append(
        daily.group_by("ad")
        .agg(
            [
                f(c).alias(c + str(i))
                for c in ("shows", "ppl", "hist", "click")
                for i, f in enumerate((pl.max, pl.min, pl.std, pl.median))
            ]
        )
        .to_pandas()
        .set_index("ad")
    )
    z = ads.to_pandas().set_index("ad").join(pd.concat(pieces, axis=1))
    z["history"] = nday
    for k in ("1", "2", "4", "7"):
        z["growth" + k] = (z["daily" + k].fillna(0) + 0.2) / (z.daily0 + 0.2)
        z["moment" + k] = (z["hc" + k] + 0.001) / (z.hc0 + 0.001)
    z["repetition"] = z.n_maxu0 / z.n0
    z["concentration"] = z.n_maxloc0 / z.n0
    z["intense"] = z.n0 / (1 + z.start0 - z.last0)
    z["batch"] = z.shows0 / z.n0
    z["avg"] = 0.52 * z.daily4.fillna(0) + 0.22 * z.daily0 + 0.26 * z.rate0
    z["base"] = z.sm0 + 0.25 / (z.avg + 1.6)
    z["pause"] = z.last0 * z.daily0
    for key in ["cat", "Title", "prefix"]:
        g = z.groupby(key)
        for col in ["daily0", "daily4", "top0", "hc0", "days0", "ctr0", "start0", "people0"]:
            z[key + col] = g[col].transform("median")
        z[key + "seen"] = g["n0"].transform("count")
    return z.drop(columns=["Title", "prefix"]).astype("float32")


def user_features(ui, v, s, ph, ctr, t):
    bu = t / DAY

    def subset(f):
        return f.filter(C("ts") <= t).with_columns(((t - C("ts")) / DAY).alias("lag"))

    v, s, ph, c = map(subset, (v, s, ph, ctr.filter(C("u").is_not_null())))
    from intent import expand, intent

    add_features = intent(ui, v, s, t)
    ui = ui.to_pandas().set_index("u")
    ui["history"] = bu
    parts = [ui, add_features]

    def add(f, e, k):
        parts.append(f.group_by("u").agg(e).to_pandas().set_index("u").add_prefix(k))

    for pref, f in [("v", v), ("s", s)]:

        def common():
            return [
                pl.len().alias("n"),
                C("lag").min().alias("last"),
                C("lag").max().alias("first"),
                C("day").n_unique().alias("days"),
                C("sess").n_unique().alias("sess"),
                C("etime").sum().alias("time"),
                C("gap").median().alias("gap"),
                C("cate").n_unique().alias("cat"),
                C("ip").n_unique().alias("ip"),
            ]

        def spec():
            if pref == "v":
                return [C("ad").n_unique().alias("ad"), C("price").median().alias("p")]
            return [
                C("click").sum().alias("c"),
                C("click").max().alias("cm"),
                C("imp").sum().alias("im"),
                C("hcs").sum().alias("exp"),
                C("hca").mean().alias("hc"),
                C("click").sum().truediv(1 + C("imp").sum()).alias("cr"),
                C("hcm").max().alias("hcm"),
                C("query").mean().alias("query"),
            ]

        a = (
            common()
            + spec()
            + [
                C("gap").last().alias("lastgap"),
                C("gap").min().alias("mingap"),
                C("gap").max().alias("maxgap"),
                C("lag").std().alias("sd"),
                C("hr").mean().alias("hour"),
                C("hr").std().alias("hsd"),
                C("hr").last().alias("hlast"),
                C("etime").mean().alias("avgtime"),
                C("etime").median().alias("typgap"),
                C("etime").std().alias("etstd"),
                C("loc").n_unique().alias("loc"),
                C("cate").last().alias("lastcat"),
                C("cate").first().alias("firstcat"),
                C("loc").last().alias("lastloc"),
                C("cate").value_counts().struct.field("count").max().alias("catn"),
                C("wkend").mean().alias("weekend"),
                (C("gap") < 10).mean().alias("fast"),
                (C("gap") > 300).mean().alias("slow"),
                (C("lag") <= 0.02).sum().alias("active"),
                (-C("lag") / 2).exp().sum().alias("decy"),
            ]
        )
        if pref == "s":
            a += [
                C("imp").mean().alias("imean"),
                C("click").mean().alias("cmean"),
                C("imp").std().alias("isd"),
                C("hcs").mean().alias("expm"),
                C("hcm").median().alias("hcmed"),
                C("hcm").mean().alias("hcmn"),
                C("hci").mean().alias("hcmi"),
                C("hca").std().alias("hcsd"),
                C("organic").mean().alias("org"),
                C("promoted").mean().alias("promo"),
                C("click1").sum().alias("c1"),
                C("click7").sum().alias("c7"),
                C("i1").sum().alias("i1"),
                C("i7").sum().alias("i7"),
                C("qlen").mean().alias("qlen"),
                C("qid").n_unique().alias("nq"),
                C("logged").mean().alias("logged"),
                C("logged").last().alias("loglast"),
                (C("imp") == 0).mean().alias("noimp"),
                C("lag").filter(C("click") > 0).min().alias("clast"),
                C("day").filter(C("click") > 0).n_unique().alias("cdays"),
                C("lag").filter(C("imp") > 0).min().alias("ilast"),
            ]
        else:
            a += [
                C("price").mean().alias("pmean"),
                C("price").min().alias("pmin"),
                C("price").max().alias("pmax"),
                C("price").std().alias("psd"),
                C("ad").value_counts().struct.field("count").max().alias("countad"),
                C("tlen").mean().alias("title"),
                C("tlen").std().alias("title_sd"),
                C("ad").is_null().mean().alias("na"),
            ]
        add(f, a, pref)
        for k in [1, 3, 6]:
            add(f.filter(C("lag") < k), common() + spec(), pref + str(k) + "_")
        for session in ["day", "sess"]:
            h = (
                f.group_by(["u", session])
                .agg(
                    (C("ts").max() - C("ts").min()).alias("dur"),
                    C("lag").min().alias("lag"),
                    pl.len().alias("n"),
                    C("cate").n_unique().alias("nc"),
                    *(
                        [C("ad").n_unique().alias("na")]
                        if pref == "v"
                        else [C("click").sum().alias("cl"), C("imp").sum().alias("im")]
                    ),
                )
                .sort(["u", "lag"])
            )
            a = [
                fn(col).alias(col + str(i))
                for col in h.columns[3:]
                for i, fn in enumerate([pl.max, pl.mean, pl.first, pl.min, pl.median, pl.std])
            ]
            a.extend(
                [
                    (C("n") == 1).mean().alias("one"),
                    (C("n") <= 3).mean().alias("small"),
                    (C("n") > 15).mean().alias("large"),
                ]
            )
            if pref == "v":
                a.extend([(C("na") <= 1).mean().alias("sa"), (C("na") <= 2).mean().alias("da")])
            else:
                a.extend([(C("cl") >= 1).mean().alias("any"), (C("cl") > 1).mean().alias("two")])
            add(h, a, pref + session + "_")
        # Shared network or dynamic IP, site-wide interests
        for key in ("ip", "cate", "loc"):
            counts = f.group_by(key).agg(C("u").n_unique().alias("nuser"), pl.len().alias("allcnt"))
            g = f.select("u", key).unique().join(counts, on=key, how="left")
            add(
                g,
                [
                    C("nuser").max().alias("pop"),
                    C("nuser").mean().alias("avg"),
                    (C("allcnt") / C("nuser")).mean().alias("intensity"),
                ],
                pref + key + "_",
            )
    add(
        ph,
        [
            pl.len().alias("n"),
            C("ad").n_unique().alias("ad"),
            C("lag").min().alias("last"),
            C("day").n_unique().alias("days"),
        ],
        "p",
    )
    c = c.join(
        c.group_by("ad").agg(pl.len().alias("pop"), C("click").sum().alias("other")), on="ad", how="left"
    )
    c = c.with_columns(((C("other") - C("click") + 0.5) / (C("pop") + 80)).alias("ctr"))
    add(
        c,
        [
            C("pop").mean().alias("pop"),
            C("pop").median().alias("med"),
            C("hc").median().alias("hcmed"),
            C("hc").mean().alias("hc"),
            C("bhc").mean().alias("bhc"),
            C("zhc").mean().alias("zero"),
            C("ctr").mean().alias("avgctr"),
            C("ctr").sum().alias("ec"),
            C("ctr").max().alias("maxctr"),
            C("top").mean().alias("top"),
            C("ad").n_unique().alias("na"),
            C("ad").filter(C("click") == 1).n_unique().alias("adscl"),
            C("ad").value_counts().struct.field("count").max().alias("repeat"),
            C("hc").filter(C("click") == 1).mean().alias("hccl"),
        ],
        "ct_",
    )
    z = pd.concat(parts, axis=1).reindex(ui.index)
    extra = {}
    for suf in ("", "1_", "3_", "6_"):
        V = z["v" + suf + "n"]
        S = z["s" + suf + "n"]
        clk = z["s" + suf + "c"]
        imp = z["s" + suf + "im"]
        extra["vps" + suf] = (V.fillna(0) + 1) / (S.fillna(0) + 1)
        extra["vpu" + suf] = z["v" + suf + "ad"] / V
        extra["bcr" + suf] = (clk + 0.7) / (imp + 100)
        extra["quality" + suf] = (clk + 0.5) / (z["s" + suf + "exp"] + 0.8)
        for pp, n in [("s", S), ("v", V)]:
            base = pp + suf
            for attr in ("days", "sess", "cat", "time", "ip"):
                extra[base + "per" + attr] = n / (z[base + attr] + 0.01)
            if suf == "":
                extra[base + "per"] = n / bu
                extra[base + "act"] = n / (z[base + "first"] + 0.5)
                extra[base + "frac"] = z[base + "days"] / bu
                extra[base + "span"] = z[base + "first"] - z[base + "last"]
                extra[base + "catpct"] = z[base + "catn"] / n
            else:
                extra[base + "rel"] = n / z[pp + "n"]
    for k in ("1", "7"):
        extra["cr" + k] = (z["sc" + k] + 0.25) / (z["si" + k] + 25)
    extra.update(
        firstgap=z.vfirst - z.sfirst,
        lastgap=z.vlast - z.slast,
        vr=z.vcountad / z.vn,
        phone=z.pn / z.vn,
        single=z.vad / z.vsess,
        crsm=(z.sc + 0.1) / (z.sim + 15),
        cradj=(z.sc + 0.4) / (z.ct_ec + 0.5),
        dupr=z.ct_na / z.sim,
        qrs=z.snq / z.sn,
        expavg=z.sexp / z.sn,
        mix=(z.vad + 1) / (z.sn + 1),
        actday=z.vdays / z.sdays,
        clickreps=z.sc / z.ct_adscl,
    )
    return expand(
        pd.concat([z, pd.DataFrame(extra)], axis=1).astype("float32").replace([np.inf, -np.inf], np.nan)
    )


def build(db):
    from adtext import ad_extra, augment, sim

    path = db.cache / "extended_full.pkl"
    if DEV and path.exists():
        return pd.read_pickle(path)
    ui, ads, v, s, ph, ctr = prep(db)
    stop = sec(db.cut)
    U = []
    A = []
    auxiliary = []
    neighbors = sim(ads)
    for b in list(range(1, stop // DAY - 3)) + [stop // DAY]:
        t = b * DAY
        u = user_features(ui, v, s, ph, ctr, t)
        ad = augment(ad_features(ads, ctr, t).join(ad_extra(ads, ctr, s, t)), neighbors)
        if t == stop:
            break

        def fut(q):
            return q.filter((C("ts") > t) & (C("ts") <= t + 4 * DAY))

        l1 = (
            fut(s)
            .group_by("u")
            .agg(
                C("click").sum().alias("click"),
                C("imp").sum().alias("imp"),
                pl.len().alias("ns"),
                C("day").n_unique().alias("ds"),
            )
            .to_pandas()
            .set_index("u")
        )
        l2 = (
            fut(v)
            .group_by("u")
            .agg(C("ad").drop_nulls().n_unique().alias("visit"), C("sess").n_unique().alias("sv"))
            .to_pandas()
            .set_index("u")
        )
        l3 = (
            fut(ctr)
            .group_by("ad")
            .agg(C("click").mean().alias("target"))
            .filter(C("target") > 0)
            .to_pandas()
            .set_index("ad")
        )
        future = pd.concat([l1, l2], axis=1)
        U.append(future[["click", "visit"]].join(u, how="inner").sort_index())
        A.append(l3.join(ad, how="inner").sort_index())
        auxiliary.append(future.reindex(U[-1].index))
        log("features", b, len(U[-1]), len(A[-1]))
    result = pd.concat(U), pd.concat(A), u, ad, pd.concat(auxiliary)
    if DEV:
        pd.to_pickle(result, path)
    return result


def train_user(db, x, z, task, joint):
    import tensor
    import torch

    tv = db.y(task)
    ids = db.query(task).UserID.to_numpy(int)
    col = "click" if task == "user-clicks" else "visit"
    y = x[col].dropna().to_numpy()
    x = x[x[col].notna()].drop(columns=["click", "visit"])
    assert np.array_equal(z.index.to_numpy(), np.arange(len(z)))
    log(task, x.shape)
    day = x.history.values
    ps = []
    aux = []
    # Predict both the requested event and a more frequent/smoother
    # auxiliary, to improve the ranking where there are few examples.
    for i in range(4):
        w = np.minimum(day / 6, 1) ** 0.6 if i % 2 == 0 else None
        p = cat(x, y > 1, z, n=145, lr=0.05, d=4 + i % 3, l2=7, w=w, seed=i, imp=i == 0, gpu=i >= 2)
        ps.append(p)
        p = cat(
            x,
            y > (0 if col == "click" else 3),
            z,
            n=141,
            lr=0.05,
            d=4 + i % 2,
            l2=7,
            w=w,
            seed=i + 15,
            gpu=i >= 2,
        )
        aux.append(p)
    t1 = np.mean(ps, 0)
    t2 = np.mean(aux, 0)
    score(task, tv, t1[ids], "cat")
    score(task, tv, t2[ids], "aux")
    thr = [0, 1, 2, 3] if col == "click" else [1, 2, 3, 5, 8, 15, 30, 60]
    l = np.stack([y > k for k in thr], axis=1).astype("f")

    def loss(p, label):
        return torch.nn.functional.binary_cross_entropy_with_logits(p, label)

    nn = []
    for i in range(10):
        keep = day >= 1 if i % 2 == 0 else ((day.max() - day) % 4 == (i // 2) % 4)
        f, t = tensor.encode(x.iloc[keep], z, seed=50 + i, mode=["rank", "both", "rank", "rank"][i % 4])
        pp = tensor.fit(
            f,
            l[keep],
            t,
            loss,
            nout=len(thr),
            epochs=12 if i % 2 else 7,
            dims=(256, 128, 64),
            drop=0.38,
            batch=2048,
            seed=120 + i,
            peak=0.0035,
            pdrop=0.13,
            select=[3, 5],
        )
        nn.append(np.mean(pp, 0)[:, int(col == "click")])
        del f, t
    net = np.mean(nn, 0)
    score(task, tv, expit(net[ids]), "ordinal")
    shift = -1.52 if col == "click" else 0.71
    main = 0.5 * net + 0.22 * logit(t1) + 0.28 * (logit(t2) + shift)
    ratio = 0.62 if col == "click" else 0.18
    p = expit((1 - ratio) * main + ratio * joint[:, int(col == "visit")])
    db.emit(task, p[ids])
    gc.collect()
    torch.cuda.empty_cache()


def train_ad(db, x, z):
    task = "ad-ctr"
    tv = db.y(task)
    ids = db.query(task).AdID
    y = np.log(x.pop("target").values)
    day = x.history.values
    log(task, x.shape)
    idx = day >= 2
    X = x.iloc[idx]
    Y = y[idx]
    w = np.minimum(day[idx] / 6, 1) ** 0.55

    def evaluate(p, name):
        score(task, tv, pd.Series(np.exp(p), index=z.index).reindex(ids).fillna(0.035).values, name)

    def base(a):
        rate = 0.4 * a.rate0 + 0.3 * a.daily4.fillna(0) + 0.3 * a.daily2.fillna(0)
        return np.log((0.25 / (rate + 1.55) + a.sm0).fillna(0.036)).values

    preds = []
    for loss, res in [("MAE", 0), ("RMSE", 0), ("RMSE", 0.9)]:
        pm = []
        for seed in range(3):
            p = cat(
                X,
                Y - res * base(X),
                z,
                cls=False,
                d=5 + seed % 3,
                n=300,
                lr=0.047,
                l2=5,
                seed=70 + seed,
                w=w,
                loss=loss,
            )
            pm.append(p + res * base(z))
        p = np.mean(pm, 0)
        evaluate(p, loss)
        preds.append(p)
    pf = []
    for i in [0, 1, 2]:
        mask = ((day.max() - day) % 4 == i) & (day >= 2)
        p = pfn(x.iloc[mask], y[mask], z, False, n=10, seed=i, fit_mode="fit_with_cache")
        evaluate(p, "pfn" + str(i))
        pf.append(p)
    p = np.mean(pf, 0)
    evaluate(p, "pfn")
    preds.append(p)
    p = np.average(preds, axis=0, weights=[0.08, 0.12, 0.16, 0.64])
    evaluate(p, "blend")
    db.emit(task, pd.Series(np.exp(p), index=z.index).reindex(ids).fillna(0.035).values)


def main():
    from multitask import paired

    db = Data("avito")
    x, a, z, b, other = build(db)
    joint = paired(x, z, other)
    for task in ("user-clicks", "user-visits"):
        train_user(db, x, z, task, joint)
    train_ad(db, a, b)


if __name__ == "__main__":
    main()
