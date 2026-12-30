"""Badge hazard for registrants without public contributions yet."""

import numpy as np
import pandas as pd
import polars as pl
from common import cat, log
from stack import cnt, idx, mn, mx, numdate, read

C = pl.col


def profiles(u):
    tx = C("AboutMe").fill_null("").str.to_lowercase()
    disp = C("DisplayName").fill_null("")
    site = C("WebsiteUrl").fill_null("").str.to_lowercase()
    loc = C("Location").fill_null("").str.to_lowercase()
    terms = [
        "data scien|machine learn|statisti|scientist|econometri|math|regress|model|probability|bayes",
        "student|universit|studying|gradua|ph\\.?d|master|academ|research|college|postdoc|doctoral",
        "bio|psycholog|medic|health|neuro|genetic",
        "python|\\br\\b|pandas|tensorflow|numpy|analy",
        "c\\+\\+|c#|\\bjava\\b|sql|server|developer|engineer",
        "[Hh][Tt][Mm][Ll]|javascript|css|wordpress|android|ios|web|php",
        "mac|linux|windows|unix|ubuntu",
        "stack(exchange|overflow)|stackoverflow|stack exchange|stack overflow",
        "blog|https?://|<a ",
        "google|microsoft|amazon|facebook",
        "enthusiast|love|like|interest",
        "I am|\\bi\\b",
        "beginner|new to|junior|curious|learning",
        "consultant|experience|professional|senior|manager|team|entrepreneur",
        "github|linkedin|twitter",
        "<img|<strong|<b>|<code>|<li>|<h1>",
        "[^\\x00-\\x7F]",
    ]
    f = [
        C("AboutMe").is_not_null().alias("bio"),
        C("Location").is_not_null().alias("location"),
        C("WebsiteUrl").is_not_null().alias("site"),
    ]
    for i, pat in enumerate(terms):
        f.append(tx.str.contains(pat).alias("bio" + str(i)))
    for i, pat in enumerate(
        [
            "india|pakistan|delhi|bangalore|mumbai|karnataka|hyderabad",
            "usa|united states|new york|ca$|ma$|wa$|boston|san francisco|, us|chicago|california|texas|canada",
            "england|uk$|united kingdom|london|australia",
            "german|france|italy|spain|belgium|netherlands|switzerland",
            "russia|china|brazil|brasil",
            "[^\\x00-\\x7F]",
        ]
    ):
        f.append(loc.str.contains(pat).alias("area" + str(i)))
    for i, pat in enumerate(
        [
            "github",
            "linkedin",
            "stackexchange|stackoverflow",
            "edu|uni|ac\\.",
            "twitter|facebook",
            "google",
            "blog|wordpress",
            "http://",
        ]
    ):
        f.append(site.str.contains(pat).alias("site" + str(i)))
    for i, pat in enumerate(
        [
            "^user[0-9]+$",
            "^User[0-9]+$",
            "^[a-zA-Z]$",
            "^[A-Z][a-z]+ [A-Z][a-z]+$",
            "^[A-Z][a-z]+$",
            "^[a-z]+$",
            "^[A-Za-z0-9_]+$",
            "^user",
            "[0-9]+$",
            "\\b(19|20)[0-9][0-9]\\b",
            "^[a-z]",
            "[A-Z].*[A-Z]",
            "[^\\x00-\\x7F]",
            "[._+-]",
            "^[A-Z][a-z]+ [A-Z]\\.?$",
            "(?i)math|data|stat|learn|machine",
        ]
    ):
        f.append(disp.str.contains(pat).alias("disp" + str(i)))
    f.extend(
        [
            disp.str.count_matches(" ").alias("space"),
            disp.str.count_matches("\\d").alias("num"),
            disp.str.count_matches("[A-Z]").alias("cap"),
            disp.str.len_chars().alias("lent"),
            tx.str.len_chars().alias("len"),
            site.str.len_chars().alias("len2"),
            loc.str.len_chars().alias("loclen"),
            loc.str.count_matches(",").alias("col"),
        ]
    )
    z = u.select(f).cast(pl.Float32).to_pandas()
    d = u["t"].to_numpy()
    net = u["AccountId"].to_numpy().astype("f")
    dates = pd.to_datetime((d - 0.01) * 86400.0, unit="s", origin="2010-01-01")
    z["hour"] = d % 1
    z["dow"] = dates.dayofweek
    z["mo"] = dates.month
    z["day"] = dates.day
    z["qtr"] = dates.quarter
    z["yr"] = dates.year
    z["iswk"] = z.dow >= 5
    top = np.maximum.accumulate(np.nan_to_num(net))
    q = np.searchsorted(top, np.nan_to_num(net)).clip(0, len(net) - 1)
    z["netage"] = d - d[q]
    z["new"] = top - net
    z["agepx"] = net / top.clip(1)
    z["ceil"] = net / np.maximum(np.arange(len(net)) * 100 + 45000, 1)
    z["account"] = net
    z["seq"] = np.r_[0, np.diff(d) * 86400]
    z["seq2"] = np.r_[0, 0, (d[2:] - d[:-2]) * 86400]
    z["first"] = (z.netage <= 1).values
    z["local"] = z.site + z.bio + z.location
    return z.astype("f")


def make(db):
    u = read(db, "users")
    feat = profiles(u)
    names = list(feat)
    ft = np.ascontiguousarray(feat.values)
    n = len(u)
    t = u["t"].to_numpy()
    first = np.full(n, 1e9)
    for k, j in [("comments", "UserId"), ("posts", "OwnerUserId"), ("votes", "UserId")]:
        rows = read(db, k, ["Id", j])
        when = mn(idx(rows[j], n), n, rows["t"].to_numpy())
        first = np.fmin(first, when)
    b = read(db, "badges", ["Id", "Name", "UserId"])
    bt = b["t"].to_numpy()
    bu = idx(b["UserId"], n)
    bn = b["Name"].to_numpy()
    h = read(db, "postHistory", ["Id", "UserId"])
    ht = h["t"].to_numpy()
    hu = idx(h["UserId"], n)
    regs = [
        "Supporter",
        "Autobiographer",
        "Informed",
        "Editor",
        "Scholar",
        "Critic",
        "Yearling",
        "Student",
        "Teacher",
        "Caucus",
        "Popular Question",
        "Commentator",
    ]
    times = []
    for nm in ["any"] + regs:
        sel = np.ones(len(bn), bool) if nm == "any" else bn == nm
        times.append(mn(bu[sel], n, bt[sel]))
    times = np.stack(times, axis=1).astype("f")
    X = []
    Y = []
    T = []
    for j in range(23, -1, -1):
        date = numdate(db.cut) - j * 91
        ids = np.flatnonzero((t <= date) & (first > date))
        s = np.searchsorted(bt, date, side="right")
        e = np.searchsorted(ht, date, side="right")
        last = date - mx(bu[:s], n, bt[:s])[ids]
        num = cnt(bu[:s], n)[ids]
        age = date - t[ids]
        # A first occurrence later than this origin is identical to no occurrence.
        mi = times[ids]
        xi = date - mi
        xi[xi < 0] = np.nan
        seen = xi >= 0
        y = np.column_stack(
            [
                age,
                age / np.maximum(date, 1),
                age % 365,
                (age + 91) % 365,
                date - t[ids] - last,
                last,
                num,
                cnt(hu[:e], n)[ids],
                date - mx(hu[:e], n, ht[:e])[ids],
                ft[ids, 0] * (1.0 - seen[:, 2]),
                ft[ids, names.index("netage")] + age,
                ft[ids, names.index("netage")] / (age + 1),
            ]
        )
        if j == 23:
            names += (
                [
                    "s_age",
                    "relage",
                    "year",
                    "advance",
                    "delay",
                    "lag",
                    "badge",
                    "edits",
                    "history",
                    "bio_not_yet",
                    "lifetime",
                    "prop",
                ]
                + ["B" + k for k in ["any"] + regs]
                + ["time" + k for k in ["any"] + regs]
            )
        mat = np.column_stack([ft[ids], y, seen, xi]).astype("f")
        if j:
            end = np.searchsorted(bt, date + 91, side="right")
            Y.append(cnt(bu[s:end], n)[ids] > 0)
            T.append(np.full(len(ids), j, "f"))
            X.append(mat)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(T), mat, ids, names


def infer(db):
    X, Y, T, Z, ids, names = make(db)
    log("inactive", X.shape, Y.mean(), len(Z))
    P = []
    for k in range(3):
        w = np.exp(-T / [15, 10, 26][k])
        w /= w.mean()
        p = cat(
            X,
            Y,
            Z,
            d=[4, 5, 6][k],
            n=[280, 360, 360][k],
            lr=0.08,
            w=w,
            l2=5,
            seed=30 + k,
            imp=names,
            rsm=0.68,
            border_count=96,
        )
        P.append(p)
    return ids, np.mean(P, 0)
