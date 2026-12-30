"""Behavioral summaries specific to the Avito browsing and click processes."""

import numpy as np
import pandas as pd
import polars as pl

C = pl.col
DAY = 86400


def intent(ui, v, s, t):
    p = []

    def add(f, e, k=""):
        p.append(f.group_by("u").agg(e).to_pandas().set_index("u").add_prefix("int_" + k))

    def many(cols, func=None):
        if func is None:
            func = [pl.mean, pl.max, pl.last]
        return [fn(col).alias(col + str(i)) for col in cols for i, fn in enumerate(func)]

    for key in ["cate", "loc"]:
        # Estimate propensity by topic / region from earlier searches
        b = s.group_by(key).agg(
            total=pl.len(),
            hits=C("click").sum(),
            users=C("u").n_unique(),
            imp=C("imp").sum(),
            mu=C("hca").mean(),
            prom=C("promoted").mean(),
            q=C("query").mean(),
            log=C("logged").mean(),
        )
        b = b.with_columns(
            ((C("hits") + 5) / (C("total") + 500)).alias("prob"),
            ((C("hits") + 5) / (C("imp") + 800)).alias("ctr"),
            ((C("hits") + 6) / (C("users") + 50)).alias("clicks"),
            (C("imp") / (C("total") + 1)).alias("opportunity"),
        )
        for f, group in [(v, "v"), (s, "s")]:
            gg = f.select("u", "ts", key).join(
                b.select(key, "prob", "ctr", "clicks", "opportunity", "mu", "q", "log", "prom"),
                on=key,
                how="left",
                maintain_order="left",
            )
            add(
                gg,
                many(["prob", "ctr", "clicks", "opportunity", "mu", "q", "log", "prom"], [pl.mean, pl.last]),
                group + key,
            )
    for f, group in [(s, "s"), (v, "v")]:
        g = f.select("u", "day", "gap", "hr", "cate", "ts", "etime", "sess", "lag")
        # diversity, intent and recent browsing context
        add(
            g,
            [(C("gap") < x).mean().alias("fast" + str(x)) for x in [2, 6, 12, 30, 60, 180, 1200]]
            + [
                (C("lag") < x).sum().alias("activity" + str(j))
                for j, x in enumerate([2 / 1440, 1 / 144, 1 / 48, 1 / 12, 1 / 6, 1 / 2, 2, 4, 8])
            ]
            + [
                (C("hr") < 7).mean().alias("late"),
                (C("hr") > 20).mean().alias("eve"),
                C("etime").sum().alias("time"),
                (C("ts") // 600).n_unique().alias("blocks"),
                (C("ts") // 3600).n_unique().alias("hours"),
                C("ts").n_unique().alias("times"),
                C("lag").mean().alias("meanlag"),
                C("lag").median().alias("medlag"),
                C("gap").filter(C("gap") < 900).mean().alias("within"),
                C("gap").filter(C("gap") > 1800).mean().alias("outside"),
                C("gap").filter(C("gap") > 1800).min().alias("sessionmin"),
                *[
                    (C("cate") == i).mean().alias("cat" + str(i))
                    for i in [0, 12, 34, 38, 47, 22, 41, 49, 50, 60]
                ],
            ],
            group,
        )
        q = g.group_by("u", "cate").agg(
            n=pl.len(),
            first=C("lag").max(),
            last=C("lag").min(),
            days=C("day").n_unique(),
            dur=C("etime").sum(),
        )
        add(
            q,
            [
                C("days").max().alias("catdays"),
                C("n").mean().alias("percat"),
                C("n").max().alias("max"),
                (C("n") == 1).mean().alias("one"),
                C("dur").max().alias("dur"),
                (C("first") - C("last")).max().alias("span"),
                ((C("n") / C("n").sum()) ** 2).sum().alias("hhi"),
            ],
            group + "topic",
        )
    a = s.group_by("u", "day").agg(
        ns=pl.len(),
        click=C("click").sum(),
        op=C("imp").sum(),
        ex=C("hcs").sum(),
        dur=C("etime").sum(),
        nq=C("qid").n_unique(),
    )
    b = v.group_by("u", "day").agg(
        nv=pl.len(),
        ad=C("ad").n_unique(),
        du=C("etime").sum(),
        typ=C("cate").n_unique(),
        price=C("price").median(),
    )
    act = (
        a.join(b, on=["u", "day"], how="full", coalesce=True)
        .fill_null(0)
        .sort(["u", "day"])
        .with_columns(
            (C("ns") + C("nv")).alias("acts"),
            (C("dur") + C("du")).alias("time"),
            ((C("ns") + 0.25) / (C("nv") + 0.5)).alias("ratio"),
            ((C("ad") + 0.25) / (C("nv") + 0.25)).alias("unique"),
            ((C("ad") + 0.5) / (C("ns") + 0.25)).alias("viewrate"),
            (C("op") / (C("ns") + 1)).alias("offer"),
            ((C("click") + 0.15) / (C("op") + 20)).alias("cr"),
            (C("op") ** 1.5).alias("oppow"),
        )
    )
    add(
        act,
        many(
            [
                "acts",
                "time",
                "ratio",
                "unique",
                "viewrate",
                "offer",
                "cr",
                "oppow",
                "ad",
                "op",
                "click",
                "ns",
                "nv",
                "dur",
                "du",
                "nq",
            ],
            [pl.mean, pl.last, pl.max],
        )
        + [
            (C("nv") == 0).mean().alias("nvt"),
            (C("ns") == 0).mean().alias("nst"),
            (C("ad") == 1).mean().alias("one"),
            ((C("ad") <= 1) & (C("ns") == 0)).mean().alias("bounced"),
            (C("acts") <= 3).mean().alias("short"),
            (C("ad") > 10).mean().alias("big"),
            (C("click") > 0).mean().alias("hit"),
            (C("click") >= 2).mean().alias("hits"),
            pl.len().alias("days"),
            (C("op") > 0).sum().alias("opdays"),
            (C("ad") > 1).sum().alias("buydays"),
        ],
        "day",
    )
    # Separate near-terminated searches from browsing at the end of day
    for f, k in [(v, "v"), (s, "s")]:
        g = f.filter(C("lag") < 3)
        add(
            g,
            [
                (C("lag") <= 0.5).sum().alias("last"),
                C("lag").min().alias("lag"),
                C("ts").n_unique().alias("nt"),
                C("gap").filter(C("gap") <= 600).median().alias("gap"),
                C("sess").n_unique().alias("sess"),
                C("etime").sum().alias("time"),
                C("cate").last().alias("cat"),
            ],
            k + "fresh",
        )
    # Pool behavioral data across devices with the same client signature.
    raw = act.group_by("u").agg(
        days=pl.len(),
        clicks=C("click").sum(),
        views=C("nv").sum(),
        shows=C("op").sum(),
        hit=(C("click").sum() > 0),
        spam=(C("click").sum() > 1),
        vdays=(C("nv") > 0).sum(),
        sdays=(C("ns") > 0).sum(),
        solo=(C("ad") == 1).sum(),
        big=(C("ad") > 10).sum(),
        se=C("ns").sum(),
        clickday=(C("click") > 0).sum(),
    )
    full = ui.join(raw, on="u", how="left").fill_null(0)
    dev = pd.DataFrame(index=pd.Index(ui["u"].to_numpy(), name="u"))
    for key in ["UserAgentOSID", "UserDeviceID", "UserAgentID", "UserAgentFamilyID"]:
        ff = full.group_by(key).agg(
            pl.len().alias("n"), *[C(col).sum().alias(col) for col in raw.columns if col != "u"]
        )
        ff = ff.with_columns(
            ((C("clicks") + 4) / (C("shows") + 700)).alias("ctr"),
            ((C("hit") + 4) / (C("n") + 50)).alias("clickshare"),
            ((C("clickday") + 4) / (C("sdays") + 40)).alias("intent"),
            ((C("solo") + 2) / (C("vdays") + 15)).alias("bounce"),
            ((C("big") + 6) / (C("vdays") + 15)).alias("repeat"),
            ((C("views") + 24) / (C("vdays") + 2)).alias("depth"),
            ((C("days") + 6) / (C("n") + 2)).alias("category"),
            ((C("se") + 20) / (C("sdays") + 2)).alias("nse"),
        )
        f = (
            ui.select("u", key)
            .join(ff, on=key, how="left")
            .select("u", "ctr", "clickshare", "intent", "bounce", "repeat", "depth", "category", "nse")
            .to_pandas()
            .set_index("u")
            .add_prefix("sig" + key)
        )
        dev = dev.join(f)
    z = pd.concat([dev] + p, axis=1).astype("f")
    return z


def expand(z):
    extra = {}
    for k in ("s", "v"):
        n = z[k + "n"]
        d = z[k + "days"]
        a = z["int_" + k + "cateprob0"]
        opp = z["int_" + k + "cateopportunity0"]
        extra[k + "intensity"] = a * (z.sn / (1 + z.sdays))
        extra[k + "work"] = opp * (z.sn / (1 + z.sdays))
        extra[k + "durint"] = a * (z.stime / (1 + z.sdays))
        extra[k + "truth"] = z.sc / (1 + a * z.sn)
        for col in ["blocks", "hours", "times"]:
            h = z["int_" + k + col]
            extra[k + col + "freq"] = n / h
            extra[k + col + "per"] = h / d
    extra["strength"] = z["int_scatemu0"] * z["sday_n1"]
    extra["typical"] = (z.sc + 0.6) / (z.sim + 75) * (z.sim / (z.sdays + 0.2))
    extra["slope"] = z.sc / (z.history + 0.1)
    extra["rate"] = z.sdays / z.history
    return (
        pd.concat([z, pd.DataFrame(extra, index=z.index)], axis=1)
        .replace([np.inf, -np.inf], np.nan)
        .astype("f")
    )
