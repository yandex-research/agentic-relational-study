"""Session, search, click and ad supply models for rel-avito."""

from datetime import datetime

import numpy as np
import polars as pl
from core import DAYS, cat, log, mat

c = pl.col
origin = datetime(2015, 4, 25)


def prep(d):
    info = d.db("UserInfo")
    info = info.with_columns([pl.len().over(k).alias("n" + k) for k in info.columns[1:]])
    ad = d.db("AdsInfo").select("AdID", "LocationID", "CategoryID", "Price", "Title", "IsContext")
    ctx = ad.filter(c("IsContext") == 1).select(
        "AdID",
        c("CategoryID").alias("ccat"),
        "Price",
        c("Title").str.len_chars().alias("tlen"),
        c("Title").str.count_matches(r"\d").alias("ndig"),
        c("Title").str.count_matches(" ").alias("nspace"),
        c("Title").str.count_matches("[a-zA-Z]").alias("nlat"),
        pl.len().over("Title").alias("ntit"),
        pl.len().over("Price").alias("nprice"),
        pl.len().over("CategoryID").alias("nc"),
        pl.len().over(c("Title").str.split(" ").list.first()).alias("nfirst"),
        (c("Price") / (c("Price").median().over("CategoryID") + 0.01)).alias("relprice"),
    )
    ad = ad.select(
        "AdID",
        c("LocationID").cast(pl.Int32),
        c("CategoryID").cast(pl.Int32),
        c("Price").cast(pl.Float32),
        c("Title").str.len_chars().alias("ntitle"),
    )
    r = d.db("SearchStream").drop_nulls("SearchID")
    r = r.filter(c("ObjectType") == 3).select(
        "SearchID",
        "AdID",
        c("Position").eq(1).alias("top"),
        c("HistCTR").cast(pl.Float32).alias("hctr"),
        c("IsClick").cast(pl.Int32).alias("clk"),
    )
    s = (
        d.db("SearchInfo")
        .rename({"SearchDate": "date", "IsUserLoggedOn": "login"})
        .with_columns(c("SearchQuery").str.len_chars().fill_null(0).alias("qlen"))
    )
    rc = r.join(s.drop("SearchQuery"), on="SearchID").sort(["date", "SearchID"])
    s = s.join(
        r.group_by("SearchID").agg(
            c("clk").sum(),
            pl.len().alias("show"),
            c("hctr").sum().alias("ectr"),
            c("hctr").max().alias("mctr"),
            c("AdID").filter(c("top")).first().alias("firstad"),
        ),
        on="SearchID",
        how="left",
    ).with_columns(c("clk", "show", "ectr", "mctr").fill_null(0))
    v = d.db("VisitStream").rename({"ViewDate": "date"}).join(ad, on="AdID", how="left")
    p = (
        d.db("PhoneRequestsStream")
        .rename({"PhoneRequestDate": "date"})
        .join(ad, on="AdID", how="left")
    )

    def events(df, group):
        return (
            df.drop_nulls("UserID")
            .sort(["UserID", "date", group])
            .with_columns(
                c("date").diff().over("UserID").dt.total_seconds().cast(pl.Float32).alias("gap"),
                c("date").dt.date().alias("day"),
                c("date").dt.hour().alias("hr"),
                c(group).is_first_distinct().over("UserID").alias("novel"),
                (c("CategoryID") != c("CategoryID").shift()).over("UserID").alias("switch"),
            )
            .with_columns((c("gap") > 1800).fill_null(True).cum_sum().over("UserID").alias("ses"))
        )

    return info, events(s, "firstad"), events(v, "AdID"), events(p, "AdID"), ctx, rc


def userfeat(tab, t):
    u, S, V, P, _, _ = tab
    days = (t - origin).days

    def aggregate(df, prefix):
        search = prefix == "s"
        visit = prefix == "v"
        df = df.filter(c("date") <= t).with_columns(
            ((t - c("date")).dt.total_seconds() / 86400).cast(pl.Float32).alias("ago")
        )
        # Cross-section popularity and click rates, and personal novelty
        if search:
            for k, n in [("CategoryID", "cat"), ("LocationID", "loc")]:
                df = df.join(
                    df.group_by(k).agg(
                        pl.len().alias("pop" + n),
                        ((c("clk").sum() + 5) / (pl.len() + 500)).alias("ctr" + n),
                    ),
                    on=k,
                    how="left",
                    maintain_order="left",
                )
        ag = [
            pl.len().alias("N"),
            c("day").n_unique().alias("days"),
            c("ago").max().alias("span"),
            c("ago").min().alias("rec"),
            c("ses").max().alias("sessions"),
            c("hr").mean().alias("hour"),
            c("hr").last().alias("lasthr"),
            c("IPID").n_unique().alias("ips"),
            c("hr").std().alias("sdhr"),
            c("switch").mean().alias("switches"),
            c("novel").mean().alias("novelty"),
            c("gap").median().alias("median"),
            c("gap").max().alias("maxgap"),
            c("gap").last().alias("lastgap"),
            c("gap").filter(c("gap") <= 1800).mean().alias("fastgap"),
            (c("gap") < 10).mean().alias("fast10"),
            (c("gap") < 60).mean().alias("fast60"),
            (c("date").dt.weekday() >= 6).mean().alias("weekend"),
            (c("ago") < 1 / 24).sum().alias("hourN"),
            (c("ago") < 0.25).sum().alias("h6N"),
            (c("ago") < 4).sum().alias("d4N"),
            (c("ago") < 1).sum().alias("d1N"),
            (c("ago") < 7).sum().alias("d7N"),
            (c("ago") * (-1 / 2)).exp().sum().alias("ewm"),
        ]
        for k in [
            "LocationID",
            "CategoryID",
            *(["firstad", "SearchQuery"] if search else ["AdID"]),
        ]:
            ag.extend(
                [c(k).n_unique().alias(k + "n"), (c(k) == c(k).last()).mean().alias(k + "eq")]
            )
        for k in ["CategoryID", "LocationID"]:
            ag.extend([c(k).last().alias(k + "last"), c(k).first().alias(k + "first")])
        if search:
            ag.extend(
                [
                    c("SearchQuery").count().alias("q"),
                    c("login").last().alias("logged"),
                    c("login").mean().alias("login"),
                    c("clk").sum().alias("cnt"),
                    c("show").sum().alias("shown"),
                    c("ectr").sum().alias("expected"),
                    c("clk").mean().alias("rate"),
                    ((c("clk").sum() + 0.5) / (0.5 + c("ectr").sum())).alias("relative"),
                    ((c("clk").sum() + 0.3) / (30 + pl.len())).alias("shrunk"),
                    c("clk").last().alias("lastclick"),
                    (c("clk") > 0).sum().alias("hits"),
                    c("day").filter(c("clk") > 0).n_unique().alias("hitdays"),
                    c("ago").filter(c("clk") > 0).min().alias("last_hit"),
                    c("ectr").filter(c("clk") > 0).mean().alias("clickability"),
                    *[
                        c(k).mean().alias("avg" + k)
                        for k in [
                            "show",
                            "qlen",
                            "ectr",
                            "mctr",
                            "popcat",
                            "poploc",
                            "ctrcat",
                            "ctrloc",
                        ]
                    ],
                    *[c(k).max().alias("max" + k) for k in ["qlen", "ectr", "mctr"]],
                    *[c("clk").filter(c("ago") < w).sum().alias("clk" + str(w)) for w in [1, 4, 7]],
                    *[
                        c(k).tail(6).mean().alias("tail" + k)
                        for k in ["login", "qlen", "ectr", "mctr", "clk", "ctrcat"]
                    ],
                ]
            )
        else:
            ag.extend(
                [
                    c("Price").median().alias("price"),
                    c("Price").last().alias("lastprice"),
                    c("ntitle").mean().alias("titlelen"),
                    *[
                        c("AdID").filter(c("ago") < w).n_unique().alias("ads" + str(w))
                        for w in [1, 4, 7]
                    ],
                ]
            )
        stat = df.group_by("UserID").agg(*ag)
        stat = stat.with_columns(
            (c("N") / c("days")).alias("rate_day"),
            (c("N") / c("sessions")).alias("rate_ses"),
            (c("N") / (c("span") + 0.5)).alias("rate_span"),
            (c("span") - c("rec")).alias("range"),
            (c("d4N") / c("N")).alias("growth"),
        )
        if visit or search:
            # Typical burst size as well as previous low-activity spells
            for k in ["ses", "day"]:
                sd = df.group_by("UserID", k).agg(
                    pl.len().alias("ne"),
                    (c("clk").sum() if search else c("AdID").n_unique()).alias("events"),
                    c("ago").min().alias("rec"),
                    (c("ago").max() - c("ago").min()).alias("span"),
                )
                sd = (
                    sd.sort(["UserID", "rec"], descending=True)
                    .group_by("UserID")
                    .agg(
                        *[
                            op.alias(k + key + name)
                            for key in ["events", "ne", "span"]
                            for name, op in [
                                ("_min", c(key).min()),
                                ("_max", c(key).max()),
                                ("_mean", c(key).mean()),
                                ("_last", c(key).last()),
                                ("_few", (c(key) <= 1).mean()),
                            ]
                        ]
                    )
                )
                stat = stat.join(sd, on="UserID")
        return stat.rename({k: prefix + k for k in stat.columns if k != "UserID"})

    for df, k in [(S, "s"), (V, "v"), (P, "p")]:
        u = u.join(aggregate(df, k), on="UserID", how="left")
    u = u.with_columns(
        *[
            (c(k).fill_null(0) / (c(j).fill_null(0) + 1)).alias(k + "per" + j)
            for k, j in [
                ("vN", "sN"),
                ("vdays", "sdays"),
                ("pN", "vN"),
                ("vAdIDn", "vN"),
                ("sd4N", "vd4N"),
                ("scnt", "sN"),
                ("sN", "sCategoryIDn"),
                ("sN", "vAdIDn"),
                ("ssessions", "sips"),
                ("vN", "vips"),
            ]
        ],
        (c("srec") - c("vrec")).alias("diffrec"),
        (c("vspan") - c("sspan")).alias("diffspan"),
        *[
            (c(k) / days).alias(k + "norm")
            for k in ["sN", "vN", "pN", "sspan", "vspan", "sdays", "vdays", "scnt", "sexpected"]
        ],
        (c("scnt").fill_null(0) / (0.5 + c("sexpected").fill_null(0))).alias("obs_ratio"),
        pl.lit(days).alias("hist"),
    )
    return u


def adfeat(tab, t):
    *_, ads, r = tab
    days = (t - origin).days
    r = r.filter(c("date") <= t).with_columns(
        ((t - c("date")).dt.total_seconds() / 86400).alias("ago"),
        (c("date").dt.weekday() >= 6).alias("weekend"),
    )
    ag = [
        c("ago").max().alias("span"),
        c("ago").min().alias("rec"),
        c("ago").mean().alias("avg_age"),
        c("date").dt.date().n_unique().alias("ndays"),
        c("LocationID").n_unique().alias("nloc"),
        c("CategoryID").n_unique().alias("ncat"),
        c("weekend").mean(),
        (c("qlen") > 0).mean().alias("queried"),
        c("login").mean(),
        c("top").mean(),
        c("hctr").std().alias("std"),
        c("hctr").max().alias("max"),
        c("hctr").median().alias("median"),
        c("hctr").last().alias("last"),
        c("hctr").n_unique().alias("nctr"),
        c("ago").filter(c("clk") == 1).min().alias("lastclick"),
        c("hctr").filter(c("clk") == 1).mean().alias("clickrate"),
    ]
    for w in [1, 2, 4, 7, 30]:
        x = c("ago") < w
        s = str(w)
        ag.extend(
            [
                x.sum().alias("n" + s),
                c("UserID").filter(x).n_unique().alias("u" + s),
                c("clk").filter(x).sum().alias("c" + s),
                c("hctr").filter(x).mean().alias("ctr" + s),
                (x.sum() / min(w, days)).alias("supply" + s),
                ((c("clk").filter(x).sum() + 1) / (x.sum() + 25)).alias("smooth" + s),
            ]
        )
    for tau in [0.5, 1.5, 4]:
        ag.append(
            ((-c("ago") / tau).exp().sum() / tau / (1 - np.exp(-days / tau))).alias("ew" + str(tau))
        )
    for k in [3, 10, 30, 100]:
        ag.extend(
            [
                c("ago").tail(k).max().alias("lat" + str(k)),
                c("hctr").tail(k).mean().alias("h" + str(k)),
            ]
        )
    byday = (
        r.group_by("AdID", c("date").dt.date())
        .agg(pl.len(), c("hctr").mean(), c("clk").sum())
        .sort(["AdID", "date"])
    )
    byday = byday.group_by("AdID").agg(
        c("len").max().alias("peak"),
        c("len").std().alias("fluct"),
        c("len").last().alias("lastn"),
        c("len").median().alias("typ"),
        c("hctr").last().alias("lasth"),
        (c("clk") > 0).sum().alias("hot_days"),
    )
    ads = ads.join(r.group_by("AdID").agg(ag), on="AdID", how="left").join(
        byday, on="AdID", how="left"
    )
    return ads.with_columns(
        pl.lit(days).alias("hist"),
        (c("u30") / c("n30")).alias("distinct"),
        (c("nloc") / c("u30")).alias("diversity"),
        (c("n30") / (c("span") + 0.1)).alias("life"),
        (c("n30") / (c("ndays"))).alias("daily"),
        (c("supply2") / (c("supply30") + 0.01)).alias("trend"),
        (c("ctr30") * c("supply30")).alias("expect"),
        (c("fluct") / c("peak")).alias("vol"),
        (c("ctr30") + 0.25 / (c("ew1.5") + 2)).alias("heur"),
    )


def frames(d, ad):
    tab = prep(d)
    t0 = origin + 2 * DAYS
    train = []
    key = "AdID" if ad else "UserID"
    func = adfeat if ad else userfeat
    for k in range((d.cut - t0).days - 3):
        t = t0 + k * DAYS

        def label(df):
            return df.filter((c("date") > t) & (c("date") <= t + 4 * DAYS))

        if ad:
            y = label(tab[-1]).group_by(key).agg(c("clk").mean().alias("ctr")).filter(c("ctr") > 0)
        else:
            y = (
                label(tab[1])
                .group_by(key)
                .agg(c("clk").sum().alias("hits"), pl.len().alias("searches"))
                .join(
                    label(tab[2])
                    .group_by(key)
                    .agg(c("AdID").drop_nulls().n_unique().alias("visits")),
                    on=key,
                    how="full",
                    coalesce=True,
                )
            )
        train.append(func(tab, t).join(y, on=key))
        log("ad" if ad else "user", t, train[-1].shape)
    return pl.concat(train).sort("hist", key), func(tab, d.cut).sort(key)


def run(d):
    from pfn import tab

    for ad in (True, False):
        tr, te = frames(d, ad)
        key = "AdID" if ad else "UserID"
        feats = [k for k in te.columns if k != key]

        # Compute forecasts for the whole reference table before any queries
        # are read. In particular TabPFN sees a fixed feature matrix.
        def save(task, p):
            out = (
                d.query(task)
                .select(key)
                .join(
                    te.select(key).with_columns(pred=pl.Series(p)),
                    on=key,
                    how="left",
                    maintain_order="left",
                )["pred"]
            )
            d.save(task, out.fill_null(0.05))

        z = mat(te, feats)
        if ad:
            x = mat(tr, feats)
            y = np.log(tr["ctr"].to_numpy())
            preds = []
            for j in range(8):
                preds.append(cat(x, y, z, "MAE", n=140, depth=4 + j % 3, lr=0.07, seed=j))
            base = np.mean(preds, axis=0)
            pf = []
            for i in [1, 0]:
                idx = tr["hist"].to_numpy() % 2 == i
                pf.append(tab(x[idx], y[idx], z, seed=1 - i, estimators=6, reg=True))
            save("ad-ctr", np.exp(0.25 * base + 0.75 * np.mean(pf, axis=0)))
            continue
        for task, target in [("user-clicks", "hits"), ("user-visits", "visits")]:
            a = tr.drop_nulls(target)
            x = mat(a, feats)
            yy = a[target].to_numpy()
            clicks = target == "hits"
            # Estimate soft labels too. These are less noisy, especially for
            # users with little prior activity. Fit across shifted windows.
            many = yy > (0 if clicks else 4)
            cap = 2 if clicks else 4
            volume = np.log1p(yy).clip(0, cap) / cap
            raw = {
                "sN",
                "vN",
                "sAdIDn",
                "vAdIDn",
                "sfirstadn",
                "sCategoryIDn",
                "vCategoryIDn",
                "ssessions",
                "vsessions",
                "sips",
                "vips",
                "sspan",
                "vspan",
                "hist",
                "sdays",
                "vdays",
                "scnt",
                "sexpected",
                "sshown",
                "shits",
                "shitdays",
            }
            idx = np.array([k not in raw for k in feats])
            pred = []
            for j, (label, wt) in enumerate(
                [(yy > 1, 0.18), (yy > 1, 0.2), (many, 0.34), (volume, 0.28)]
            ):
                sel = slice(None) if j == 1 else idx
                x0 = x[:, sel]
                z0 = z[:, sel]
                members = [
                    cat(
                        x0,
                        label.astype(float),
                        z0,
                        loss="CrossEntropy",
                        n=105 if clicks else 135,
                        lr=0.068,
                        depth=4 + seed % 3,
                        l2_leaf_reg=6,
                        seed=seed,
                    )
                    for seed in range(5)
                ]
                p = np.mean(members, axis=0)
                if j == 2:
                    p = 0.65 * p**1.5 if clicks else 1 - (1 - p) * 0.45
                if j == 3:
                    p = p * 0.65 if clicks else 1 - (1 - p) * 0.35
                pred.append(wt * p)
            boost = sum(pred)
            if clicks:
                # Recent, non-overlapping single-period prompts.
                pf = []
                small = [
                    k
                    for k in feats
                    if k in ["UserAgentID", "UserDeviceID", "UserAgentFamilyID", "UserAgentOSID"]
                    or (
                        not any(
                            q in k
                            for q in [
                                "ses",
                                "dayev",
                                "dayne",
                                "dayspan",
                                "last",
                                "avg",
                                "switch",
                                "Nnorm",
                                "IPID",
                                "hour",
                                "span",
                                "growth",
                                "loc",
                                "Location",
                                "hist",
                            ]
                        )
                        and not k.startswith("p")
                    )
                    or k
                    in [
                        "savgectr",
                        "savgctrcat",
                        "pN",
                        "prec",
                        "pdays",
                        "sspan",
                        "vspan",
                        "sCategoryIDlast",
                        "vCategoryIDlast",
                        "sdayne_max",
                        "vsesevents_mean",
                        "vdayevents_max",
                        "vsesevents_min",
                        "vdayevents_min",
                        "vsesevents_last",
                        "ssessions",
                        "vsessions",
                        "shitdays",
                        "slast_hit",
                        "slogin",
                        "smaxmctr",
                        "sdayevents_max",
                    ]
                ]
                for r in [0, 4]:
                    ctx = a.filter(c("hist") == a["hist"].max() - r)
                    pf.append(
                        tab(
                            mat(ctx, small),
                            (ctx[target].to_numpy() > 1).astype(int),
                            mat(te, small),
                            seed=9 + r,
                            estimators=4,
                        )
                    )
                boost = 0.7 * boost + 0.2 * pf[0] + 0.1 * pf[1]
            save(task, boost)
