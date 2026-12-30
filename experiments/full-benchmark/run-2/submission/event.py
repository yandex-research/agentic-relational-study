"""Invitation frequency, response propensity and the user's social neighborhood."""

import numpy as np
import polars as pl
from core import DAYS, cat, log, mat

c = pl.col


def history(d):
    f = d.db("user_friends").drop_nulls("user")
    u = (
        d.db("users")
        .rename({"user_id": "user"})
        .join(f.group_by("user").len(name="friends"), on="user", how="left")
    )
    f = f.drop_nulls().unique().sort("user", "friend")
    a = d.db("event_attendees").rename({"user_id": "user"})
    a = a.with_columns(
        (c("status") == k).cast(pl.Int32).alias(j)
        for j, k in zip(["y", "m", "n", "iv"], ["yes", "maybe", "no", "invited"])
    )
    agg = (
        a.group_by("event")
        .agg(
            pl.len().cast(pl.Int32).alias("size"),
            c("user").count().alias("known"),
            *[c(k).sum().alias("e" + k) for k in ["iv", "y", "m", "n"]],
        )
        .with_columns(
            ((c("ey") + c("em") + 0.5) / (c("size") + 2)).alias("erate"),
            (c("eiv") / c("size")).alias("eignore"),
            (c("known") / c("size")).alias("samp"),
        )
    )
    a = a.drop_nulls("user").join(agg, on="event").with_columns((c("y") + c("m")).alias("go"))
    e = (
        d.scan("events")
        .select("event_id", "user_id", "start_time", "lat", "lng", "city", "country", "c_other")
        .collect()
    )
    a = a.join(
        e.rename({"event_id": "event", "user_id": "creator"}).drop("start_time"), on="event"
    ).sort("start_time")
    i = d.db("event_interest")
    return u, f, a, e, i


def features(src, t):
    U, F, A, E, I = src
    u = U.filter(c("joinedAt") <= t).with_columns(
        ((t - c("joinedAt")).dt.total_seconds() / 86400).alias("age"),
        ((c("joinedAt").dt.hour() + c("timezone") / 60) % 24).alias("join_hr"),
        c("joinedAt").dt.weekday().alias("join_day"),
        (c("gender") == "female").alias("female"),
        (c("locale") == "en_US").alias("us"),
        c("locale").len().over("locale").alias("nloc"),
        c("location").len().over("location").alias("ncity"),
        c("timezone").len().over("timezone").alias("ntz"),
        c("location").str.len_chars().alias("loclen"),
    )
    maxid = u["user"].max()
    f = F.filter((c("user") <= maxid) & (c("friend") <= maxid))
    e = E.filter(c("start_time") <= t)
    i = I.filter(c("timestamp") <= t).with_columns(
        (c("event").is_null() | (c("event") > e["event_id"].max())).alias("open")
    )
    u = u.join(
        i.group_by("user").agg(
            pl.len().alias("ni"),
            c("invited").sum().alias("nii"),
            c("interested").mean().alias("ii"),
            c("not_interested").mean(),
            (t - c("timestamp").max()).dt.total_days().alias("lasti"),
            c("open").sum().alias("opens"),
            c("interested").filter(c("open")).sum().alias("interest_open"),
            c("invited").filter(c("open")).sum().alias("invite_open"),
        ),
        on="user",
        how="left",
    )
    u = u.join(
        e.drop_nulls("user_id")
        .group_by("user_id")
        .agg(
            pl.len().alias("created"),
            (t - c("start_time").max()).dt.total_days().alias("last_created"),
        ),
        left_on="user",
        right_on="user_id",
        how="left",
    )
    a = A.filter((c("start_time") <= t) & (c("user") <= maxid)).with_columns(
        ((t - c("start_time")).dt.total_seconds() / 86400).alias("ago"),
        (c("creator") == c("user")).fill_null(False).alias("self"),
    )
    a = a.with_columns(
        (c("ago") / 7).floor().alias("week"), (c("ago") / 7 * (-1)).exp().alias("decay")
    )
    # multiple moving windows, smoothed rates and a weekly occupancy model
    ex = []
    for k in ("go", "iv", "y", "m", "n"):
        idx = c(k) == 1
        ex.extend(
            [
                c(k).sum().alias(k),
                c(k).mean().alias(k + "_pct"),
                c(k).last().alias(k + "_last"),
                c("ago").filter(idx).min().alias(k + "_rec"),
                c("week").filter(idx).n_unique().alias(k + "_weeks"),
                (c(k) * c("decay")).sum().alias(k + "_ema"),
                c("size").filter(idx).median().alias(k + "_size"),
            ]
        )
    for w in [3, 7, 14, 28, 56]:
        ix = c("ago") < w
        ex.extend(
            [
                ix.sum().alias("cnt" + str(w)),
                *[c(k).filter(ix).sum().alias(k + str(w)) for k in ["iv", "go", "y", "m", "n"]],
                *[c(k).filter(ix).mean().alias(k + "_prop" + str(w)) for k in ["iv", "go"]],
            ]
        )
    for k in ("size", "ey", "erate", "eignore", "samp", "known", "c_other", "lat", "lng", "self"):
        ex.extend(
            [
                c(k).mean().alias("av_" + k),
                c(k).max().alias("max_" + k),
                c(k).last().alias("last_" + k),
            ]
        )
    ex.extend([c(k).min().alias("min_" + k) for k in ["size", "erate", "eignore", "known"]])
    past = a.group_by("user").agg(
        *ex,
        pl.len().cast(pl.Int32).alias("N"),
        c("week").n_unique().alias("weeks"),
        c("ago").max().alias("span"),
        c("ago").min().alias("rec"),
        c("decay").sum().alias("ema"),
        c("city").n_unique().alias("cities"),
        c("ago").diff().abs().median().alias("gap"),
        c("start_time").dt.date().n_unique().alias("days"),
        c("go").tail(4).mean().alias("tail4p"),
        c("iv").tail(4).mean().alias("tail4i"),
        c("erate").filter(c("go") == 1).mean().alias("go_pop"),
        c("erate").filter(c("iv") == 1).mean().alias("iv_pop"),
    )
    wk = (
        a.group_by("user", "week")
        .agg(c("go").sum(), c("iv").sum(), pl.len().alias("N"))
        .group_by("user")
        .agg(
            *[
                op.alias(k + s)
                for k in ["go", "iv", "N"]
                for s, op in [
                    ("_max", c(k).max()),
                    ("_avg", c(k).mean()),
                    ("_hot", (c(k) > 2).mean()),
                ]
            ]
        )
    )
    past = past.join(wk, on="user").with_columns(
        ((c("go") + 0.3) / (c("N") + 1)).alias("att_sm"),
        ((c("iv") + 1) / (c("N") + 1.5)).alias("iv_sm"),
        ((c("go_ema") + 0.2) / (c("ema") + 0.8)).alias("pdecay"),
        ((c("go_weeks") + 0.4) / (c("weeks") + 1)).alias("att_occ"),
        (c("go") / (c("N") * c("av_erate") + 0.3)).alias("adjgo"),
        (c("iv") / (c("N") * c("av_eignore") + 0.3)).alias("adjiv"),
        *[
            (c(k) / (c("span") + 10) * 7).alias(k + "_wk")
            for k in ["N", "iv", "go", "y", "m", "n", "weeks", "days"]
        ],
    )
    u = u.join(past, on="user", how="left").with_columns(
        (c("span") - c("age")).alias("prejoin"),
        (c("friends") / (c("N") + 0.5)).alias("fr_ev"),
        (c("friends") / (c("iv") + 0.5)).alias("fr_iv"),
    )
    neigh = f.join(
        u.select(
            "user",
            "timezone",
            "friends",
            "birthyear",
            "age",
            "N",
            "go",
            "iv",
            "att_sm",
            "N_wk",
            "iv_wk",
            "go_wk",
            "ni",
        ),
        left_on="friend",
        right_on="user",
    ).with_columns((c("friend") - c("user")).abs().alias("udiff"))
    social = neigh.group_by("user").agg(
        pl.len().alias("friends_in"),
        c("udiff").min().alias("min_diff"),
        c("udiff").median().alias("med_diff"),
        (c("friend") < c("user")).sum().alias("before"),
        c("N").count().alias("active"),
        c("ni").count().alias("interest_f"),
        c("timezone").n_unique().alias("ftz"),
        *[
            op.alias("f_" + k + s)
            for k in [
                "friends",
                "birthyear",
                "age",
                "N",
                "go",
                "iv",
                "att_sm",
                "N_wk",
                "iv_wk",
                "go_wk",
            ]
            for s, op in [("_avg", c(k).mean()), ("_max", c(k).max())]
        ],
    )
    u = u.join(social, on="user", how="left").with_columns(
        (c("friends_in") / (c("friends") + 1)).alias("in_rate"),
        (c("active") / (c("friends_in") + 1)).alias("active_rate"),
    )
    return contextual(u.drop("locale", "location", "joinedAt", "gender"), a, f)


def get_frames(d):
    src = history(d)
    a = src[2]
    frames = []
    # offset training weeks; no future information in any feature
    for k in range(7, 123, 2):
        t = d.cut - k * DAYS
        y = (
            a.filter((c("start_time") > t) & (c("start_time") <= t + 7 * DAYS))
            .group_by("user")
            .agg(c("go").sum().alias("target"), (c("iv").sum() > 2).alias("ignore"))
        )
        frames.append(features(src, t).join(y, on="user").with_columns(lag=pl.lit(k)))
    return pl.concat(frames).sort(["lag", "user"]), features(src, d.cut)


def glfeatures(data):
    def f(k):
        return data[k].fill_null(0).to_numpy().astype(float)

    N = f("N")
    G = f("go")
    I = f("iv")
    AGE = f("age")
    span = f("span")
    x = [
        N < 1,
        I < 1,
        f("timezone") > 0,
        (f("timezone") == 420),
        f("female"),
        AGE < 14,
        np.maximum(AGE, 0),
        f("us"),
    ]
    x[-2] = np.log1p(x[-2])
    for k in [
        "N",
        "go",
        "y",
        "m",
        "iv",
        "n",
        "go_ema",
        "iv_ema",
        "cnt14",
        "iv14",
        "go14",
        "ema",
        "weeks",
        "days",
        "span",
        "rec",
        "iv_rec",
        "go_rec",
        "iv_weeks",
        "go_weeks",
        "friends",
        "friends_in",
        "active",
        "fr_ev",
        "ni",
        "age",
        "created",
        "max_size",
        "av_size",
        "av_erate",
        "av_known",
        "f_N_avg",
        "f_go_avg",
        "f_iv_avg",
        "f_friends_avg",
        "last_size",
        "nloc",
        "ncity",
        "days",
    ]:
        x.append(np.log1p(np.maximum(f(k), 0)))
    x.extend(
        [
            f(k)
            for k in [
                "att_sm",
                "att_occ",
                "iv_sm",
                "active_rate",
                "pdecay",
                "av_eignore",
                "av_erate",
                "go_pct",
                "iv_pct",
                "go_prop14",
                "iv_prop14",
                "go_hot",
                "iv_hot",
            ]
        ]
    )
    for a, b in [(G, I), (I, N - I), (G, N - G)]:
        x += [
            np.log((a + 0.5) / (b + 0.7)),
            a / (a + b + 0.1),
            np.log((a + 0.3) / (span + 12)),
            np.log((a + 1) / (np.maximum(AGE, span) + 10)),
        ]
    A = f("av_erate")
    x.extend(
        [
            np.log1p(G / (A * N + 0.3)),
            np.log1p(I / (N * (1 - A) + 0.4)),
            f("tail4p"),
            f("tail4i"),
            f("go_last"),
            f("iv_last"),
        ]
    )
    return np.column_stack(x)


def run(d):
    tr, te = get_frames(d)
    keys = [k for k in te.columns if k != "user"]
    log(tr.shape, te.shape)
    x = mat(tr, keys)
    z = mat(te, keys)
    lag = tr["lag"].to_numpy()
    weight = np.exp(-lag / 66) + 0.2

    def estimate(y, mode):
        ps = []
        for seed in range(10):
            sel = (lag % 6 == [1, 3, 5][seed % 3]) if seed < 6 else (lag > 0)
            if mode == "repeat" and seed % 2:
                sel = sel & (tr["go14"].fill_null(0).to_numpy() > 0)
            pr = cat(
                x[sel],
                y[sel],
                z,
                weight=weight[sel],
                seed=seed,
                depth=[4, 5, 6, 5][seed % 4],
                lr=0.055,
                n=125 if mode != "multi" else 95,
                l2_leaf_reg=4,
                random_strength=1.5,
            )
            ps.append(pr)
        return np.mean(ps, axis=0)

    pos = tr["target"].to_numpy()
    attend = estimate(pos > 0, "attend")
    multi = estimate(pos > 1, "multi")
    repeat = estimate(pos > 0, "repeat")
    ig = estimate(tr["ignore"].to_numpy(), "ignore")
    # The many alternative starts overlap. Average short prompts with
    # widely spaced examples and a shrinkage model on count ratios.
    from pfn import tab
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    gx = scaler.fit_transform(glfeatures(tr))
    gz = scaler.transform(glfeatures(te))

    def smooth(target):
        glm = (
            LogisticRegression(C=0.06, solver="lbfgs", max_iter=400)
            .fit(gx, target, sample_weight=np.exp(-lag / 80))
            .predict_proba(gz)[:, 1]
        )
        short = []
        for i in range(3):
            sel = lag % 6 == 1 + 2 * i
            short.append(
                tab(x[sel, :198], target[sel].astype(int), z[:, :198], seed=i, estimators=4)
            )
        return glm, np.mean(short, axis=0)

    gog, gop = smooth(pos > 0)
    igg, igp = smooth(tr["ignore"].to_numpy())
    r = 0.48 * attend + 0.26 * repeat + 0.13 * gog + 0.13 * gop
    ig = 0.35 * ig + 0.30 * igg + 0.35 * igp
    count = (0.7 * attend + 0.1 * gog + 0.2 * gop > 0.52).astype(float) + (multi > 0.55)
    for task, p in {"user-attendance": count, "user-ignore": ig, "user-repeat": r}.items():
        pred = (
            d.query(task)
            .select("user")
            .join(
                te.select("user").with_columns(pred=pl.Series(p)),
                on="user",
                how="left",
                maintain_order="left",
            )["pred"]
        )
        d.save(task, pred.fill_null(0 if task == "user-attendance" else 0.2))


def contextual(u, a, f):
    # Compare response behavior with that of co-invitees. The old event is
    # the unit for collaborative signals, not the next batch of users.
    a = a.join(
        u.select("user", "age", "friends", "timezone", "birthyear"),
        on="user",
        maintain_order="left",
    )
    base = a.group_by("event").agg(
        pl.len().cast(pl.Float32).alias("nue"),
        c("go").sum().alias("peery"),
        c("iv").sum().alias("peeri"),
        c("friends").mean().alias("peerf"),
        c("birthyear").mean().alias("peerage"),
    )
    a = a.join(base, on="event", maintain_order="left").with_columns(
        ((c("peery") - c("go") + c("erate")) / c("nue")).alias("prate"),
        ((c("peeri") - c("iv") + c("eignore")) / c("nue")).alias("qrate"),
        ((c("ey") + c("em") - c("go") + 0.5) / (c("size") + 1)).alias("invacc"),
        c("ago").sub(c("age")).alias("offset"),
    )
    ex = []
    for k in ["prate", "qrate", "peerf", "peerage", "invacc"]:
        ex.extend([c(k).mean().alias(k), c(k).last().alias(k + "last")])
    for key, idx in [
        ("before", c("offset") >= 0),
        ("near", c("offset").abs() < 10),
        ("post", c("offset") < 0),
        ("solo", c("nue") == 1),
        ("lg", c("size") >= 2000),
        ("sm", c("size") < 200),
    ]:
        ex.extend(
            [
                idx.sum().alias(key + "n"),
                c("iv").filter(idx).sum().alias(key + "i"),
                c("go").filter(idx).sum().alias(key + "g"),
                c("go").filter(idx).mean().alias(key + "p"),
            ]
        )
    for k in ["go", "iv", "n"]:
        ex.extend(
            [
                c("ago").filter(c(k) == 1).max().alias(k + "span"),
                c("ago").filter(c(k) == 1).diff().abs().median().alias(k + "gap"),
            ]
        )
    a2 = a.group_by("user").agg(
        *ex,
        c("lat").std().alias("latdev"),
        c("lng").std().alias("lngdev"),
        c("go").filter(c("status") != "invited").mean().alias("responded"),
        (c("nue") > 1).mean().alias("mass"),
        (c("ago") < 21).mean().alias("ratio3"),
        c("start_time").dt.weekday().n_unique().alias("dow"),
        c("invacc").mean().alias("expect_g"),
        c("invacc").filter(c("go") == 1).mean().alias("expect_g_true"),
    )
    u = u.join(a2, on="user", how="left")
    # Distinct dates / response concentrations. Smooth rates with a
    # beta-like prior and explicitly separate volume from response bias.
    return u.with_columns(
        (c("go") / (c("expect_g") * c("N") + 0.6)).alias("rgo"),
        ((c("go") + 0.6) / (c("prate") * c("N") + 0.6)).alias("rp"),
        ((c("go") + 0.5) / (c("N") - c("go") + 1)).alias("odds"),
        ((c("iv") + 0.5) / (c("N") - c("iv") + 1)).alias("oddi"),
        (c("iv") / (c("age") + 14)).alias("ivage"),
        (c("go") / (c("age") + 14)).alias("goage"),
        (c("friends") / (c("age") + 14)).alias("fage"),
        (c("iv") / ((c("friends") + 50).sqrt())).alias("ifreq"),
        (c("iv") / (c("ivspan") + 20)).alias("ivrate"),
        (c("go") / (c("gospan") + 20)).alias("gorate"),
        ((c("go") + 0.25) / (c("go") + c("n") + 0.4)).alias("respond_yes"),
        ((c("go") + c("n") + 0.4) / (c("N") + 1.0)).alias("prop_response"),
        ((c("N") + 1.0) / (c("age") + 15)).alias("strength"),
        (c("go14") - c("go") * 14 / (c("span") + 7)).alias("gtrend"),
        (c("iv14") - c("iv") * 14 / (c("span") + 7)).alias("itrend"),
        ((c("go14") + 0.3) / (c("cnt14") + 1.0)).alias("prob_recent"),
    )
