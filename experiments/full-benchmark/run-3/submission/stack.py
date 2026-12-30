"""Stack Exchange: snapshots at both post and member level, with explicit
question/answer propagation, reputation, achievement and threshold features.
"""

import gc
import sys

import numpy as np
import pandas as pd
import polars as pl
from common import SEED, Data, log, xgb
from groups import Group, dense, keys

EPOCH = pd.Timestamp("2000-01-01")
DAY = pd.Timedelta(days=1)


def day(t):
    return (t - EPOCH) / DAY


def read(d):
    p = d.db("posts", "CreationDate").sort("Id")
    u = d.db("users", "CreationDate").sort("Id")
    N = len(p)
    M = len(u)
    assert p["Id"].max() == N - 1 and u["Id"].max() == M - 1

    def asint(x):
        return x.fill_null(-1).cast(pl.Int32).to_numpy()

    def intkey(x):
        return x.fill_null(0).hash(seed=3).to_numpy()

    def dates(x):
        return np.asarray((x.to_numpy() - EPOCH.to_datetime64()) / np.timedelta64(1, "D"))

    b = pl.col("Body").fill_null("")
    tag = pl.col("Tags").fill_null("")
    ti = pl.col("Title").fill_null("")
    meta = (
        p.select(
            [
                ti.str.len_chars().alias("titlelen"),
                ti.str.count_matches(" ").alias("twords"),
                ti.str.count_matches("\\?").alias("tqm"),
                ti.str.count_matches("\\$").alias("tmath"),
                ti.str.contains("(?i)^how").alias("thow"),
                ti.str.contains("(?i)^what").alias("twhat"),
                ti.str.contains("(?i)^why").alias("twhy"),
                ti.str.contains("(?i)difference|vs\\.? |versus|compare").alias("tvs"),
                ti.str.contains("(?i)\\bexample|intuition|explain|understand|mean|interpret").alias(
                    "texplain"
                ),
                ti.str.contains("(?i)\\br\\b|python|spss|stata").alias("tsoft"),
                ti.str.contains("(?i)\\bI\\b|\\bmy\\b").alias("tself"),
                ti.str.contains("^[a-z]").alias("tlower"),
                b.str.len_chars().alias("length"),
                b.str.count_matches(" ").alias("words"),
                b.str.count_matches("<p>").alias("par"),
                b.str.count_matches("<a ").alias("links"),
                b.str.count_matches("<img").alias("img"),
                b.str.count_matches("\\$").alias("math"),
                b.str.count_matches("<code>").alias("code"),
                b.str.count_matches("<strong>").alias("bold"),
                b.str.count_matches("\\?").alias("qm"),
                b.str.contains("(?i)thank|please|appreciate").alias("thanks"),
                b.str.contains("(?i)\\bi |\\bmy ").alias("self"),
                b.str.count_matches("\\b[0-9]+").alias("numbers"),
                tag.str.count_matches("<").alias("ntags"),
                tag.str.len_chars().alias("taglen"),
                tag.str.contains("<self-study>").alias("selfstudy"),
                tag.str.contains("<r>|<python>").alias("software"),
                tag.str.contains("<machine-learning>|<deep-learning>|<neural-networks>").alias(
                    "ml"
                ),
                tag.str.contains("<regression>|<logistic>").alias("reg"),
                pl.col("OwnerDisplayName").is_not_null().alias("display"),
                pl.col("ContentLicense").str.contains("4\\.0").alias("cc4"),
                pl.col("CreationDate").dt.hour().alias("hour"),
                pl.col("CreationDate").dt.weekday().alias("dow"),
            ]
        )
        .fill_null(0)
        .to_pandas()
        .astype("float32")
    )
    tag1 = keys(p.select(tag.str.extract(r"<([^>]+)>", 1))[:, 0].to_numpy())
    tags = keys(p["Tags"].to_numpy())
    titleh = p.select(ti.str.to_lowercase().str.strip_chars().hash(seed=7))[:, 0].to_numpy()
    tagh = p.select(tag.hash(seed=7))[:, 0].to_numpy()
    plain = p.select(b.str.replace_all("<[^>]*>", "").str.replace_all("[^a-zA-Z]", ""))[:, 0]
    plen = plain.str.len_chars().to_numpy()
    phash = plain.hash(seed=7).to_numpy()
    owner = asint(p["OwnerUserId"])
    pa = asint(p["ParentId"])
    kind = asint(p["PostTypeId"])
    pt = dates(p["CreationDate"])
    un = pl.col("DisplayName").fill_null("")
    bio = pl.col("AboutMe").fill_null("")
    co = pl.col("Location").fill_null("")
    url = pl.col("WebsiteUrl").fill_null("")
    user = (
        u.select(
            "AccountId",
            un.str.len_chars().alias("namelen"),
            un.str.contains("(?i)^user[0-9]+$").alias("auto"),
            un.str.contains(" ").alias("fullname"),
            un.str.contains("[0-9]").alias("digit"),
            un.str.contains("^[A-Z]").alias("upper"),
            un.str.contains("^[A-Z][a-z]+ [A-Z][a-z]+$").alias("real"),
            un.str.contains("^[a-z]+$").alias("lower"),
            bio.str.len_chars().alias("bio"),
            bio.str.contains(
                "(?i)statistic|machine learning|research|math|data sci|analyst|probability|bayesian"
            ).alias("expert"),
            bio.str.contains("(?i)professor|ph\\.?d|student|university").alias("acad"),
            bio.str.contains("(?i)developer|engineer|programmer|software").alias("engineer"),
            bio.str.contains("(?i)student|learning|new to").alias("learn"),
            bio.str.count_matches("href").alias("link"),
            co.str.len_chars().alias("loclen"),
            co.str.contains("(?i)india|bangalore|delhi").alias("india"),
            co.str.contains("(?i)usa|united states|ny|ca,").alias("usa"),
            co.str.contains("(?i)kingdom|london|uk").alias("uk"),
            url.str.len_chars().alias("url"),
            url.str.contains("(?i)github|stackoverflow|stackexchange").alias("social"),
            pl.col("CreationDate").dt.hour().alias("uhour"),
            pl.col("CreationDate").dt.weekday().alias("uday"),
        )
        .to_pandas()
        .astype("float32")
    )
    ut = dates(u["CreationDate"])
    account = user.AccountId.fillna(-1).to_numpy()
    # global account age relative to local account creation cohort
    frontier = np.maximum.accumulate(account)
    user["account_fraction"] = account / np.maximum(frontier, 1)
    user["account_gap"] = frontier - account
    user["network_age"] = ut - ut[np.searchsorted(frontier, account)]
    user["id"] = np.arange(M, dtype="float32")

    def event(table, names, tc="CreationDate"):
        x = d.db(table, tc, [tc] + list(names.values())).sort(tc)
        v = {k: asint(x[c]) for k, c in names.items()}
        v["t"] = dates(x[tc])
        return v

    bc = d.db("badges", "Date", ["UserId", "Class", "Name", "TagBased", "Date"]).sort("Date")
    badges = {
        "t": dates(bc["Date"]),
        "u": asint(bc["UserId"]),
        "type": asint(bc["Class"]),
        "name": bc["Name"].to_numpy(),
        "tag": asint(bc["TagBased"]),
    }
    votes = event("votes", {"u": "UserId", "p": "PostId", "type": "VoteTypeId"})
    links = event("postLinks", {"src": "PostId", "dst": "RelatedPostId", "type": "LinkTypeId"})
    c = d.db("comments", "CreationDate", ["UserId", "PostId", "CreationDate", "Text"]).sort(
        "CreationDate"
    )
    comments = {
        "t": dates(c["CreationDate"]),
        "p": asint(c["PostId"]),
        "u": asint(c["UserId"]),
        "len": c["Text"].str.len_chars().fill_null(0).to_numpy(),
    }
    hi = d.db(
        "postHistory",
        "CreationDate",
        ["UserId", "PostId", "CreationDate", "PostHistoryTypeId", "Text", "ContentLicense"],
    ).sort("CreationDate")
    ht = pl.col("Text").fill_null("")
    plain = hi.select(ht.str.replace_all("[^a-zA-Z]", ""))[:, 0]
    h = {
        "t": dates(hi["CreationDate"]),
        "type": asint(hi["PostHistoryTypeId"]),
        "p": asint(hi["PostId"]),
        "u": asint(hi["UserId"]),
        "len": plain.str.len_chars().to_numpy(),
        "rawhash": hi.select(ht.hash(seed=7))[:, 0].to_numpy(),
        "titlehash": hi.select(ht.str.to_lowercase().str.strip_chars().hash(seed=7))[
            :, 0
        ].to_numpy(),
        "phash": plain.hash(seed=7).to_numpy(),
    }
    log("prepared", N, M)
    return dict(
        p=meta,
        user=user,
        tag=tag1,
        tags=tags,
        titleh=titleh,
        tagh=tagh,
        phash=phash,
        plen=plen,
        owner=owner,
        pa=pa,
        kind=kind,
        pt=pt,
        ut=ut,
        b=badges,
        v=votes,
        c=comments,
        h=h,
        l=links,
    )


def bc(n, i, w=None):
    return np.bincount(i, weights=w, minlength=n).astype("float32")


def mx(n, i, w, fill=0):
    a = np.full(n, fill, dtype="float32")
    np.maximum.at(a, i, w)
    return a


def mn(n, i, w, fill=9999):
    a = np.full(n, fill, dtype="float32")
    np.minimum.at(a, i, w)
    return a


def activity(D, n, key, index, age, intervals=(), rich=0):
    # event arrays have already been truncated at snapshot time
    D[key] = total = bc(n, index)
    D[key + "_last"] = last = mn(n, index, age)
    for h in intervals:
        D[key + str(h)] = bc(n, index[age < h])
    if rich:
        D[key + "_first"] = mx(n, index, age)
        D[key + "_avg"] = bc(n, index, age) / np.maximum(total, 1)
        D[key + "_freq"] = total / (D[key + "_first"] + 10)
        D[key + "_decay"] = bc(n, index, np.exp(-age / 90))
        D[key + "_decay365"] = bc(n, index, np.exp(-age / 365))
    if rich > 1:
        order = np.lexsort((age, index))
        g = Group(index[order])
        a = age[order]
        for k in [2, 3, 5, 10, 20]:
            D[key + f"_ago{k}"] = dense(n, g.id, g.nth(a, k), 9999)
        isday = np.r_[True, a[1:].astype(int) != a[:-1].astype(int)]
        isday[g.s] = True
        D[key + "_days"] = bc(n, index[order][isday])
        D[key + "_density"] = total / np.maximum(D[key + "_days"], 1)
        D[key + "_act91"] = bc(n, index[order][isday & (a < 91)])
        gap = np.diff(a, prepend=0)
        gap[g.s] = 0
        D[key + "_maxgap"] = dense(n, g.id, g.max(gap))
        D[key + "_timefrac"] = last / (1 + D[key + "_first"])
        D[key + "_rel"] = last * D[key + "_days"] / (D[key + "_first"] + 7)


def snapshot(z, date, train):
    t = day(date)
    modern = t >= day(pd.Timestamp("2019-11-13"))
    n = np.searchsorted(z["pt"], t, side="right")
    m = np.searchsorted(z["ut"], t, side="right")
    pt = z["pt"][:n]
    ut = z["ut"][:m]
    age = t - pt
    who = z["owner"][:n]
    pa = z["pa"][:n]
    kind = z["kind"][:n]
    idp = np.arange(n)
    valid = (who >= 0) & (who < m)
    qtype = kind == 1
    ans = (kind == 2) & (pa >= 0) & (pa < n)
    np.where(ans, pa, idp)
    um = z["user"].iloc[:m]
    pm = z["p"].iloc[:n]

    def hist(k):
        stop = np.searchsorted(z[k]["t"], t, side="right")
        return {name: a[:stop] for name, a in z[k].items()}

    c = hist("c")
    v = hist("v")
    b = hist("b")
    h = hist("h")
    l = hist("l")
    U = {}
    P = {}
    # Voters are mostly anonymous; for scoring, count incoming votes, not outgoing ones.
    vv = (v["p"] >= 0) & (v["p"] < n)
    vu = (v["u"] >= 0) & (v["u"] < m)
    for k, i, windows, rich in [
        ("up", 2, [1, 7, 14, 28, 60, 91, 182, 273, 365, 546, 730], 2),
        ("dn", 3, [91, 365], 0),
        ("accept", 1, [91], 0),
        ("close", 6, [], 0),
        ("bounty", 9, [], 0),
        ("other", -1, [91], 0),
    ]:
        mask = vv & ((v["type"] == i) if i > 0 else (v["type"] >= 4))
        posts = v["p"][mask]
        lag = t - v["t"][mask]
        activity(P, n, k, posts, lag, windows, rich)
        if i in (2, 3, 1):
            fi = valid[posts]
            activity(
                U,
                m,
                "given_" + k,
                who[posts[fi]],
                lag[fi],
                [28, 91, 182, 365] if i == 2 else [91],
                1 if i == 2 else 0,
            )
        if i == 2:
            P["late"] = bc(n, posts[(age[posts] - lag) > 14])
            P["initial"] = P["up"] - P["late"]
            P["late90"] = bc(n, posts[(age[posts] - lag) > 90])
            P["late365"] = bc(n, posts[(age[posts] - lag) > 365])
            notnew = (age[posts] - lag) > 7
            activity(P, n, "after", posts[notnew], lag[notnew], [91, 365], 1)
    P["age"] = age
    P["score"] = P["up"] - P["dn"]
    P["answer"] = ans
    for w in [28, 91, 182, 365, 730]:
        P["vrate" + str(w)] = P["up" + str(w)] / (np.minimum(age, w) + 10)
    P["trend"] = (P["up91"] + 0.3) / (P["up365"] + 1.2)
    P["trend2"] = (P["up182"] + 0.5) / (P["up730"] + 2.0)
    P["quality"] = P["up"] / (P["dn"] + 1)
    P["upage"] = P["up"] / (age + 20)
    P["nonlaunch"] = P["late"] / (age + 90)
    P["lifespan"] = P["up_first"] - P["up_last"]
    cc = (c["p"] >= 0) & (c["p"] < n)
    cu = (c["u"] >= 0) & (c["u"] < m)
    activity(P, n, "com", c["p"][cc], t - c["t"][cc], [7, 28, 91, 365], 1)
    other = cc & (c["u"] != who[c["p"].clip(0, n - 1)])
    activity(P, n, "reply", c["p"][other], t - c["t"][other], [91])
    posts = c["p"][other]
    fi = valid[posts]
    activity(U, m, "get_com", who[posts[fi]], (t - c["t"][other])[fi], [7, 28, 91, 365], 1)
    for k, i in [("out", "src"), ("in", "dst")]:
        h1 = (l[i] >= 0) & (l[i] < n)
        activity(P, n, k, l[i][h1], t - l["t"][h1], [91, 365])
    hp = (h["p"] >= 0) & (h["p"] < n)
    hu = (h["u"] >= 0) & (h["u"] < m)
    ed = (h["type"] >= 4) & (h["type"] <= 9)
    for k, mask in [
        ("edit", ed),
        ("otheredit", ed & (h["u"] != who[h["p"].clip(0, n - 1)])),
        ("revision", h["type"] > 9),
        ("closed", h["type"] == 10),
    ]:
        mask = mask & hp
        activity(P, n, k, h["p"][mask], t - h["t"][mask], [28, 91] if k != "closed" else [])
    # Compare the archived post fields (post creation table) with prior revisions.
    # For body, compare plain letters and also use a soft length discrepancy.
    for k, typ, hh, zz in [
        ("title", 1, "titlehash", "titleh"),
        ("tags", 3, "rawhash", "tagh"),
        ("body", 2, "phash", "phash"),
    ]:
        i = np.flatnonzero(hp & np.isin(h["type"], [typ, typ + 3, typ + 6]))
        p = h["p"][i]
        last = np.full(n, -1, dtype="int32")
        np.maximum.at(last, p, i)
        P[k + "_diff"] = (last >= 0) & (h[hh][last] != z[zz][:n])
        if typ == 2:
            length = h["len"][last].astype("float32")
            plen = z["plen"][:n].astype("float32")
            P["dlen"] = plen - length
            P["dfrac"] = (plen - length) / (length + 1)
            P["absdiff"] = np.abs(P["dfrac"])
            P["diffbig"] = P["absdiff"] > 0.15
    # Roll answers up into their question. Keep both aggregate and strongest-answer measures.
    qi = pa[ans]
    P["an"] = bc(n, qi)
    P["anlast"] = mn(n, qi, age[ans])
    P["anfirst"] = mx(n, qi, age[ans])
    P["an91"] = bc(n, qi[age[ans] < 91])
    for k in [
        "up",
        "score",
        "dn",
        "accept",
        "com",
        "up7",
        "up28",
        "up91",
        "up182",
        "up365",
        "up730",
        "late",
        "late90",
        "after_decay",
        "up_decay365",
        "up_days",
        "edit",
        "other",
        "body_diff",
        "diffbig",
    ]:
        a = P[k][ans]
        P["a_" + k] = bc(n, qi, a)
        if k in ["up", "score", "up91", "up365", "late", "up730"]:
            P["best_" + k] = mx(n, qi, a)
    for k in ["up_last", "com_last", "edit_last", "after_last", "other_last", "accept_last"]:
        P["a_" + k] = mn(n, qi, P[k][ans])
    for k in ["words", "links", "math", "par", "code", "img", "self"]:
        a = pm[k].values[ans]
        P["a_" + k] = bc(n, qi, a)
        P["best_" + k] = mx(n, qi, a)
    P["thr_score"] = P["up"] + P["a_up"]
    P["thr_recent"] = P["up91"] + P["a_up91"]
    P["a_ageprop"] = P["anlast"] / (age + 1)
    P["thr_lag"] = np.minimum(P["up_last"], P["a_up_last"])
    P["thr_pop"] = P["up365"] + P["a_up365"]
    P["thr_new"] = P["up28"] + P["a_up28"]
    P["a_ctfrac"] = P["a_up"] / (P["up"] + 0.5)
    P["a_bestfrac"] = P["best_up"] / (P["a_up"] + 0.5)
    for k in ["tag", "tags"]:
        tg = z[k][:n]
        ct = bc(tg.max() + 1, tg)
        P[k + "freq"] = ct[tg]
        for name in ["late", "up91", "up365", "up", "an", "a_up", "thr_pop"]:
            P[k + name] = (bc(len(ct), tg, P[name])[tg] - P[name]) / (ct[tg] + 3)
    # Member activity streams: first party events matched by the official definition
    evs = []
    ages = []
    for key, index, a, rich in [
        ("post", who[valid], age[valid], 1),
        ("com", c["u"][cu], t - c["t"][cu], 1),
        ("vote", v["u"][vu], t - v["t"][vu], 0),
    ]:
        activity(U, m, key, index, a, [1, 7, 28, 91, 182, 365, 730] if rich else [91], rich)
        evs.append(index)
        ages.append(a)
    activity(
        U,
        m,
        "any",
        np.concatenate(evs),
        np.concatenate(ages),
        [1, 3, 7, 14, 28, 45, 60, 91, 182, 273, 365, 546, 730],
        2,
    )
    for key, mask in [("hist", hu), ("edit", hu & ed), ("bump", hu & (h["type"] > 9))]:
        activity(U, m, key, h["u"][mask], t - h["t"][mask], [7, 28, 91, 365], int(key == "edit"))
    U["lastact"] = np.minimum(U["hist_last"], U["any_last"])
    U["history"] = t - ut
    U["time_to_first"] = U["history"] - U["any_first"]
    U["commentwords"] = bc(m, c["u"][cu], c["len"][cu])
    U["meancom"] = U["commentwords"] / np.maximum(1, U["com"])
    U["postfrac"] = U["post"] / (U["any"] + 0.1)
    for interval in [7, 28, 91, 182, 365]:
        U["speed" + str(interval)] = U["any" + str(interval)] / (
            1 + np.minimum(U["history"], interval)
        )
    U["change"] = (U["any91"] + 1) / (U["any365"] + 4)
    U["actrate"] = U["any"] / (U["history"] + 30)
    # Post-level evidence for badge thresholds and subsequent user activity.
    for key, mask in [("q", valid & qtype), ("a", valid & ans)]:
        ids = who[mask]
        activity(U, m, key, ids, age[mask], [7, 28, 91, 182, 365], 1)
        for name in [
            "up",
            "dn",
            "score",
            "accept",
            "up91",
            "up365",
            "com",
            "late",
            "late90",
            "other",
            "after_decay",
            "up_days",
            "edit",
            "body_diff",
            "title_diff",
            "tags_diff",
            "diffbig",
        ] + (
            ["an", "a_accept", "a_up", "thr_score", "thr_pop", "thr_recent", "in", "out", "closed"]
            if key == "q"
            else []
        ):
            value = P[name][mask]
            U[key + name] = bc(m, ids, value)
            if name in [
                "up",
                "score",
                "up91",
                "up365",
                "an",
                "a_up",
                "thr_pop",
                "thr_score",
                "thr_recent",
            ]:
                U[key + name + "_max"] = mx(m, ids, value)
        for name in ["up_last", "after_last", "edit_last", "reply_last"] + (
            ["anlast", "thr_lag", "in_last", "a_accept_last"] if key == "q" else []
        ):
            U[key + name] = mn(m, ids, P[name][mask])
        for name in [
            "words",
            "math",
            "links",
            "par",
            "qm",
            "self",
            "code",
            "img",
            "thanks",
            "cc4",
        ] + (
            ["titlelen", "ntags", "twhat", "tvs", "selfstudy", "software", "ml"]
            if key == "q"
            else []
        ):
            a = pm[name].values[mask]
            U[key + name + "_mean"] = bc(m, ids, a) / np.maximum(1, U[key])
            if name in ["words", "titlelen"]:
                U[key + name + "_max"] = mx(m, ids, a)
        score = P["score"][mask]
        for num in [1, 5, 10, 25, 100]:
            label = key + "score" + str(num)
            U[label + "_cnt"] = bc(m, ids[score >= num])
            near = score < num
            U[label + "_dist"] = mn(m, ids[near], num - score[near])
            close = ((num - score) <= 1) & near
            U[label + "_rec"] = mn(m, ids[close], P["up_last"][mask][close])
            U[label + "_rate"] = mx(
                m, ids[near], (P["up365"][mask][near] + 0.1) / (num - score[near])
            )
        if key == "q":
            for k in [
                "tagfreq",
                "tagup",
                "tagan",
                "tagthr_pop",
                "taglate",
                "quality",
                "upage",
                "a_bestfrac",
            ]:
                U["q" + k + "_mean"] = bc(m, ids, P[k][mask]) / np.maximum(1, U[key])
            U["noanswers"] = bc(m, ids[P["an"][mask] == 0])
            U["notaccepted"] = bc(m, ids[(P["an"][mask] > 0) & (P["a_accept"][mask] == 0)])
            U["hasanswer"] = bc(m, ids[P["an"][mask] > 0])
            U["newanswer"] = bc(m, ids[P["anlast"][mask] < 91])
        else:
            for k in ["thr_score", "thr_pop", "up", "thr_recent", "age"]:
                U["parent_" + k] = bc(m, ids, P[k][pa[mask]])
    bu = (b["u"] >= 0) & (b["u"] < m)
    bage = t - b["t"]
    activity(U, m, "badge", b["u"][bu], bage[bu], [1, 7, 28, 91, 182, 365, 730], 2)
    U["tags"] = bc(m, b["u"][bu], b["tag"][bu])
    U["badgerate"] = U["badge"] / (U["history"] + 100)
    for num in [1, 2, 3]:
        mask = bu & (b["type"] == num)
        activity(U, m, "class" + str(num), b["u"][mask], bage[mask], [91, 365])
    for name in [
        "Yearling",
        "Student",
        "Editor",
        "Scholar",
        "Teacher",
        "Informed",
        "Autobiographer",
        "Commentator",
        "Supporter",
        "Nice Answer",
        "Nice Question",
        "Popular Question",
        "Notable Question",
        "Famous Question",
        "Revival",
        "Necromancer",
        "Enlightened",
        "Good Answer",
        "Good Question",
        "Critic",
        "Curious",
        "Custodian",
        "Tumbleweed",
        "Announcer",
        "Promoter",
        "Citizen Patrol",
        "Caucus",
    ]:
        k = "b" + name.replace(" ", "")
        mask = bu & (b["name"] == name)
        activity(U, m, k, b["u"][mask], bage[mask], [])
        if name in (
            "Yearling",
            "Popular Question",
            "Notable Question",
            "Famous Question",
            "Nice Question",
            "Nice Answer",
        ):
            U[k + "_first"] = mx(m, b["u"][mask], bage[mask])
            U[k + "_91"] = bc(m, b["u"][mask & (bage < 91)])
    # Reconstruct a reputation proxy and the calendar/points gates for Yearling.
    rep = (
        10 * U["aup"]
        + (10 if modern else 5) * U["qup"]
        - 2 * U["given_dn"]
        + 15 * U["aaccept"]
        + 2 * U["qa_accept"]
    )
    U["rep"] = rep
    U["rep_perpost"] = rep / np.maximum(U["post"], 1)
    U["fromans"] = U["aup"] / (U["given_up"] + 1)
    U["velocity"] = 10 * U["given_up91"] + 15 * U["given_accept91"]
    U["year"] = yr = U["history"] / 365.2425
    U["yrfrac"] = yr % 1
    U["anniv"] = (yr + 91 / 365.2425) // 1 > yr // 1
    U["byeargap"] = yr - U["bYearling"]
    U["yearpay"] = need = (U["bYearling"] + 1) * 200 - rep
    U["yrthreshold"] = th = (U["bYearling"] + 1) - yr
    U["newyear"] = (th <= 91 / 365.2425) & (th > 0)
    U["ready"] = U["newyear"] & (need <= 0)
    U["readyassoc"] = U["newyear"] & (need <= 100)
    U["eligible"] = (th <= 91 / 365.2425) & (need <= 100) & (need > -10)
    U["delta100"] = np.abs(need - 100)
    U["delta"] = np.abs(need)
    U["speedrep"] = (need - 50) / (U["velocity"] + 10)
    U["yr_slope"] = need / (U["given_up365"] * 2.5 + 5)
    U["assoc_ok"] = U["bYearling"] * 200 - rep
    U["assoc_hint"] = (U["bSupporter"] > 0) & (rep < 15)
    U["noautobio"] = (um.bio.values > 0) & (U["bAutobiographer"] == 0)
    U["newuser"] = U["history"] < 91
    U["passive"] = U["history"] - U["badge_first"]
    U["rec_act"] = np.minimum(U["badge_last"], U["lastact"])
    U["nice_elig"] = U["qscore10_cnt"] + U["ascore10_cnt"] - U["bNiceQuestion"] - U["bNiceAnswer"]
    U["allvotes"] = U["given_up365"] + U["qthr_pop"]
    U["allperpost"] = U["allvotes"] / (U["post"] + 0.5)
    # Approximate progress towards the view milestones using previous badges.
    for k, j in [
        ("PopularQuestion", "q"),
        ("NotableQuestion", "bPopularQuestion"),
        ("FamousQuestion", "bNotableQuestion"),
    ]:
        num = U["b" + k]
        left = U[j] - num
        U[k + "left"] = left
        U[k + "share"] = num / np.maximum(1, U[j])
        U[k + "exposure"] = U["qthr_pop"] / np.maximum(1, left)
    U["timepopular"] = U["q_first"] - U["bPopularQuestion_first"]
    U["timenotable"] = U["q_first"] - U["bNotableQuestion_first"]
    U["pop_progress"] = U["bPopularQuestion_first"] / (np.maximum(0, U["timepopular"]) + 60)
    U["not_progress"] = U["bNotableQuestion_first"] / (np.maximum(0, U["timenotable"]) + 60)
    U["not_prev"] = U["bNotableQuestion_last"] / (
        np.maximum(0, U["bPopularQuestion_last"] - U["bNotableQuestion_last"]) + 1
    )
    U["modern"] = np.full(m, modern)
    U["time"] = np.full(m, t)
    use = np.flatnonzero(qtype & valid)
    author = who[use]
    dfp = pd.concat(
        [
            pd.DataFrame({k: a[use] for k, a in P.items()}, index=use, dtype="float32"),
            pm.iloc[use],
            pd.DataFrame(
                {
                    "o_" + k: U[k][author]
                    for k in [
                        "q",
                        "a",
                        "rep",
                        "given_up",
                        "given_up91",
                        "com",
                        "any",
                        "badge",
                        "badge_last",
                        "year",
                        "bPopularQuestion",
                        "bNotableQuestion",
                        "bFamousQuestion",
                        "bPopularQuestion_last",
                        "bNotableQuestion_last",
                        "bFamousQuestion_last",
                        "bStudent",
                        "bYearling",
                        "qup_max",
                        "qa_up_max",
                        "qthr_pop",
                        "qthr_score",
                        "qthr_score_max",
                        "qscore10_cnt",
                        "pop_progress",
                        "not_progress",
                        "modern",
                        "time",
                    ]
                },
                index=use,
                dtype="float32",
            ),
        ],
        axis=1,
    )
    dfp["firsttime"] = age[use] / (U["history"][author] + 1)
    dfp["share"] = (P["thr_score"][use] + 0.1) / (U["qthr_score"][author] + 0.2)
    dfp["poptime"] = age[use] - U["bPopularQuestion_last"][author]
    dfp["notabletime"] = age[use] - U["bNotableQuestion_last"][author]
    dfp["pid"] = use.astype("float32")
    dfp["owner"] = author.astype("float32")
    dfu = pd.concat([pd.DataFrame(U, dtype="float32"), um], axis=1)
    if train:
        # Labels only. These require all events up to t + 91 to be in the history.
        def future(k):
            return (z[k]["t"] > t) & (z[k]["t"] <= t + 91)

        future_up = z["v"]["p"][future("v") & (z["v"]["type"] == 2)]
        dfp["y"] = bc(n, future_up[(future_up >= 0) & (future_up < n)])[use]
        bb = z["b"]
        upcoming = future("b") & (bb["u"] >= 0) & (bb["u"] < m)
        dfu["yb"] = (bc(m, bb["u"][upcoming]) > 0).astype("int8")
        au = np.concatenate(
            [z[k]["u"][future(k)] for k in ["v", "c"]]
            + [z["owner"][(z["pt"] > t) & (z["pt"] <= t + 91)]]
        )
        dfu["ye"] = (bc(m, au[(au >= 0) & (au < m)]) > 0).astype("int8")
        for label, names in {
            "yv": ["Popular Question", "Notable Question", "Famous Question"],
            "yy": ["Yearling"],
            "yn": ["Nice Answer", "Nice Question", "Good Answer", "Good Question"],
            "ya": ["Autobiographer"],
        }.items():
            dfu[label] = (bc(m, bb["u"][upcoming & np.isin(bb["name"], names)]) > 0).astype("int8")
    return dfp, dfu


def features(d):
    z = read(d)
    # Densify more recent history, in particular after the Nov 2019 change
    # to question reputation. Include long-range history for seasonality.
    origins = sorted(d.train("user-badge").timestamp.unique())[-18:]
    origins = [pd.Timestamp(t) for t in origins]
    origins = sorted(origins + [z - DAY * i for z in origins[-5:] for i in [30, 60]])
    for t in [d.cut] + origins[::-1]:
        if (d.work / f"u{t.date()}.parquet").exists():
            continue
        train = t < d.cut
        if train:
            assert t + 91 * DAY <= d.cut
        log("snapshot", t)
        p, u = snapshot(z, t, train)
        log(p.shape, u.shape)
        p.to_parquet(d.work / f"p{t.date()}.parquet")
        u.to_parquet(d.work / f"u{t.date()}.parquet")
        del p, u
        gc.collect()


def train_user(d, task):
    from neural import net

    eng = task == "user-engagement"
    files = sorted(d.work.glob("u2*.parquet"))
    rng = np.random.default_rng(SEED)

    def load(f):
        x = pd.read_parquet(f)
        if eng:
            return x[x["any"] > 0].copy()
        # random case-control sampling to keep the very sparse task tractable
        # (fixed ratio across snapshots)
        return x[(x.yb == 1) | (rng.random(len(x)) < 0.55)].copy()

    v = pd.read_parquet(files[-1]).reindex(d.query(task)["OwnerUserId" if eng else "UserId"])
    x = pd.concat([load(f) for f in files[:-1]])
    labels = x[["ye", "yb", "yv", "yy", "yn", "ya"]].values.astype("float32")
    ix = 0 if eng else 1
    y = labels[:, ix]
    x = x[v.columns]
    t = x.time.values
    wt = np.exp(0.0011 * (t - t.max()))
    if not eng:
        bad = (t > day(pd.Timestamp("2019-08-13"))) & (t < day(pd.Timestamp("2019-11-14")))
        wt[bad] *= 0.45  # system-wide retrospective reputation adjustment
        wt *= np.where(y == 0, 1.35, 0.75)
    log("training", task, x.shape)
    p = xgb(x, y, v, it=230 if eng else 300, depth=7, lr=0.075, wt=wt, params={"max_bin": 96})
    cols = [k for k in x if k not in ["time", "id", "AccountId"]]
    f = net(
        x[cols],
        v[cols],
        labels,
        epochs=7 if eng else 8,
        wt=wt,
        batch=6144,
        nmodels=4,
        lr=0.0026,
        drop=0.245,
    )[:, ix]
    d.output(task, 0.52 * p + 0.48 * f, True)


def active_poisson(x, y, v):
    # The median is usually zero. For the upper tail, model upvotes per
    # unit of exposure, with an offset pooling recent question / answer votes.
    def select(x):
        return (
            (x.up365 >= 1) | (x.thr_pop >= 2) | (x.up >= 6) | (x.age < 7) | (x.thr_score >= 10)
        ).values

    def more(x):
        # exposure features
        h = x.age.clip(lower=1)
        a = (x.after_decay365 + 0.28) * 91 / (365 * (1 - np.exp(-(h + 65) / 365)))
        b = (x.a_up_decay365 + 0.40) * 91 / (365 * (1 - np.exp(-(h + 65) / 365)))
        c = (x.late90 + 0.25) * 91 / h.clip(lower=180)
        w = x.up365 / np.minimum(365, h + 90) * 91
        r = ((x.late + 0.25) / (x.thr_score + 1.0)).clip(0.05, 0.95)
        pri = a * 0.54 + c * 0.20 + w * 0.26
        prior = pri * 0.55 + (0.05 + a + b) * (0.25 + 0.26 * r)
        D = {"decayrate": a, "arate": b, "long": c, "rate": w, "r": r, "pri": pri, "prior": prior}
        for days in [91, 182, 365, 730]:
            recent = x["a_up" + str(days)] + x["up" + str(days)]
            D["share" + str(days)] = (x["up" + str(days)] + 1) / (recent + 2)
            D["vol" + str(days)] = recent / np.minimum(days, h + 70) * 91
            D["postratio" + str(days)] = (x["after_decay"] + 0.15) / (prior + 0.1)
            D["lateprop" + str(days)] = (
                x["after" + str(days)] if days in [91, 365] else x["up" + str(days)]
            ) / (x["up" + str(days)] + 1)
        return pd.concat([x, pd.DataFrame(D).astype("float32")], axis=1)

    ix = select(x)
    iv = select(v)
    xh = more(x.loc[ix])
    q = more(v.loc[iv])
    w = np.exp(0.0016 * (xh.o_time.values - xh.o_time.max()))
    base = xh.prior.to_numpy() + 0.08
    model = xgb(
        xh,
        y[ix] / base,
        q,
        False,
        it=240,
        depth=6,
        lr=0.08,
        wt=w * base,
        loss="count:poisson",
        params={"max_bin": 96},
    )
    return dense(len(v), np.flatnonzero(iv), model * (q.prior.values + 0.08))


def train_post(d):
    from neural import net

    files = sorted(d.work.glob("p2*.parquet"))
    v = pd.read_parquet(files[-1]).reindex(d.query("post-votes").PostId)
    x = pd.concat([pd.read_parquet(f) for f in files[:-1]])
    y = x.pop("y").values
    t = x.o_time.values
    w = np.exp(0.0012 * (t - t.max()))
    log("training post votes", x.shape)
    count = xgb(
        x,
        y,
        v,
        False,
        it=300,
        depth=7,
        lr=0.075,
        loss="count:poisson",
        wt=w,
        params={"max_bin": 96},
    )
    th = np.arange(0, 22)
    tar = (y[:, None] > th).astype("float32")
    cols = [k for k in x if k not in ["pid", "owner", "o_time"]]
    p = net(x[cols], v[cols], tar, epochs=8, wt=w, batch=6144, nmodels=5, lr=0.0027, drop=0.24)
    # Sum of ordinal exceedance probabilities gives another estimate of
    # the Poisson rate. Approximate the integer median by rounding lambda-1/6.
    mix = 0.40 * active_poisson(x, y, v) + 0.30 * p.sum(axis=1) + 0.30 * count
    pred = np.rint(0.91 * mix - 0.16).clip(0, 40)
    d.output("post-votes", pred)


if __name__ == "__main__":
    d = Data("stack", "--val" in sys.argv)
    features(d)
    gc.collect()
    train_user(d, "user-engagement")
    gc.collect()
    train_user(d, "user-badge")
    gc.collect()
    train_post(d)
