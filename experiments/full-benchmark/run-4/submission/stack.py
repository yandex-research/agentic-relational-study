"""Stack Exchange: micro (post), macro (user) dynamic aggregate features.
All time calculations (including aggregates at related nodes) use the same
snapshot. The badge model includes features about specific achievement rules.
"""

import gc
import html
import json
import re

import numpy as np
import pandas as pd
import polars as pl
from common import DEV, SEED, TD, Data, cat, lgb, log, score, xgb_model
from scipy.special import expit, logit

C = pl.col
D = 86400 * 1e9
EPOCH = pd.Timestamp("2010-01-01").value / D


def numdate(d):
    return d.value / D - EPOCH


def cnt(ids, n, v=None):
    return np.bincount(ids, v, minlength=n + 1)[:n].astype(np.float32)


def mx(ids, n, v, base=np.nan):
    z = np.full(n + 1, base, dtype="f")
    np.fmax.at(z, ids, v)
    return z[:n]


def mn(ids, n, v, base=np.nan):
    return -mx(ids, n, -v, -base)


def total(m, k):
    return np.where(m > 0, k, 0)


def idx(x, n):
    return np.minimum(n, x.fill_null(n).to_numpy().astype(np.int32))


def lookup(a, ids, fill=np.nan):
    return np.append(a, fill)[ids]


def read(db, name, cols=None):
    date = "Date" if name == "badges" else "CreationDate"
    df = db.scan(name, date)
    if cols is not None:
        df = df.select(*cols, date)
    df = df.with_columns((C(date).cast(pl.Int64) / D - EPOCH).alias("t")).sort("Id").collect()
    assert np.array_equal(df["Id"].to_numpy(), np.arange(len(df)))
    return df


def text_feats(df, cols):
    expr = []
    for key in cols:
        k = C(key).fill_null("")
        name = key.lower()
        expr += [
            k.str.len_chars().alias(name + "_len"),
            k.str.count_matches(" ").alias(name + "_words"),
            k.str.count_matches(r"\d").alias(name + "_digits"),
            k.str.count_matches(r"[A-Z]").alias(name + "_caps"),
            k.str.count_matches("[^a-zA-Z0-9 ]").alias(name + "_spec"),
        ]
        if key in ["Body", "Title", "Text", "AboutMe"]:
            for i, pat in enumerate(
                [
                    r"<a |https?:|www\.",
                    r"\?",
                    r"(?i)\bi\b|\bmy\b",
                    r"(?i)help|thank|sorry|please",
                    r"<code|<pre|`",
                    r'class="math-|\$',
                    r"(?i)\bhow|\bwhat|\bwhich|\bwhy",
                    r"(?i)edit|update|ps:",
                    r"<img",
                    r"\n",
                ]
            ):
                expr.append(k.str.count_matches(pat).alias(name + "_" + str(i)))
    return df.select(expr).cast(pl.Float32).to_numpy()


def token_sig(s, is_body=False):
    # Compare the version in posts with recorded edits using a lossy
    # Markdown/HTML-invariant sketch. Versions in posts are part of the DB.
    if not s:
        return 0, 0, 0
    if is_body:
        s = re.sub(r"<[^>]+>", " ", s)
    tokens = re.findall("[a-zA-Z]{3,}", html.unescape(s))
    return len(tokens), sum(map(len, tokens)), sum(ord(k[0]) for k in tokens)


class Graph:
    def __init__(self, db):
        u = read(db, "users")
        p = read(db, "posts")
        b = read(db, "badges")
        h = read(db, "postHistory", ["Id", "PostId", "UserId", "PostHistoryTypeId", "Text"])
        c = read(db, "comments")
        v = read(db, "votes")
        l = read(db, "postLinks")
        self.n = n = len(u)
        self.m = m = len(p)
        self.ut = u["t"].to_numpy()
        self.pt = p["t"].to_numpy()
        self.uc = u.select("AccountId", "t").to_numpy()[:, 0]
        self.us = (
            u.select(
                C("AccountId").cast(pl.Float32).alias("account"),
                C("DisplayName").str.contains("^user[0-9]+$").alias("anon"),
                C("Location").is_not_null().alias("location"),
                C("WebsiteUrl").is_not_null().alias("url"),
                C("AboutMe").is_not_null().alias("bio"),
                C("DisplayName").str.contains("^[A-Z][a-z]+ [A-Z][a-z]+$").alias("realname"),
                C("WebsiteUrl").str.contains("github|stackoverflow|linkedin").alias("site"),
                C("AboutMe").str.contains("(?i)statisti|math|data sci|learning|research").alias("stats"),
                C("AboutMe").str.contains("(?i)student|phd|master").alias("student"),
            )
            .cast(pl.Float32)
            .to_pandas()
        )
        self.udisp = u["DisplayName"].fill_null("").to_numpy()
        self.us["hour"] = self.ut % 1
        self.us["weekday"] = np.floor(self.ut + 4) % 7
        tf = text_feats(u, ["DisplayName", "Location", "AboutMe", "WebsiteUrl"])
        self.us = pd.concat(
            [self.us, pd.DataFrame(tf, columns=["profile" + str(i) for i in range(tf.shape[1])])], axis=1
        )
        self.owner = idx(p["OwnerUserId"], n)
        self.type = typ = p["PostTypeId"].to_numpy()
        self.par = par = idx(p["ParentId"], m)
        self.root = np.where(typ == 1, np.arange(m), par)
        self.question = typ == 1
        self.tf = text_feats(p, ["Title", "Tags", "Body"])
        self.title = p["Title"].fill_null("").to_numpy()
        self.tags = p["Tags"].fill_null("").to_numpy()
        self.tagg = pd.factorize(p["Tags"].fill_null("").str.split(">").list.first().to_numpy())[0]
        self.pbody = np.asarray([token_sig(x, True) for x in p["Body"].to_list()], np.float32)
        self.bu = idx(b["UserId"], n)
        self.bt = b["t"].to_numpy()
        self.bn = b["Name"].to_numpy()
        self.bc = b["Class"].to_numpy()
        self.hp = idx(h["PostId"], m)
        self.hu = idx(h["UserId"], n)
        self.ht = h["t"].to_numpy()
        self.hkind = h["PostHistoryTypeId"].to_numpy()
        self.hsig = np.zeros((len(h), 3), np.float32)
        k = np.isin(self.hkind, [2, 5, 8])
        self.hsig[k] = np.asarray(
            [token_sig(txt) for txt in h.filter(pl.Series(k))["Text"].to_list()], np.float32
        )
        self.hdiff = np.zeros(len(h), bool)
        for kinds, col in [([1, 4, 7], self.title), ([3, 6, 9], self.tags)]:
            sel = np.isin(self.hkind, kinds)
            self.hdiff[sel] = h.filter(pl.Series(sel))["Text"].fill_null("").to_numpy() != lookup(
                col, self.hp[sel], fill=""
            )
        self.cu = idx(c["UserId"], n)
        self.cp = idx(c["PostId"], m)
        self.ct = c["t"].to_numpy()
        self.ctf = text_feats(c, ["Text"])
        self.vp = idx(v["PostId"], m)
        self.vu = idx(v["UserId"], n)
        self.vt = v["t"].to_numpy()
        self.vk = v["VoteTypeId"].to_numpy()
        self.lt = l["t"].to_numpy()
        self.link = idx(l["RelatedPostId"], m)
        self.fr = idx(l["PostId"], m)
        self.first = np.empty(m, np.int32)
        self.first.fill(m)
        np.minimum.at(self.first, par[par < m], np.flatnonzero(par < m))
        self.up = self.vk == 2
        log("stack preprocessed", n, m)


class Snapshot:
    def __init__(self, g, t):
        self.g = g
        self.t = t
        self.n = g.n
        self.m = g.m
        self.U = {}
        self.P = {}
        self.ut = np.searchsorted(g.ut, t, "right")
        self.pt = np.searchsorted(g.pt, t, "right")

    def stream(self, k, ids, ts, windows, out="u", level=0):
        # ts ordered, censored at the snapshot; ids include a sentinel index for null
        if out == "u":
            n = self.n
            col = self.U
        else:
            n = self.m
            col = self.P
        t = self.t
        col[k] = tot = cnt(ids, n)
        v = np.full(n + 1, -1, np.int32)
        v[ids] = np.arange(len(ids))
        last = v[:n]
        dates = np.append(ts, np.nan)
        col[k + "lag"] = (t - dates[last]).astype("f")
        for w in windows:
            j = np.searchsorted(ts, t - w, "right")
            col[k + "w" + str(w)] = cnt(ids[j:], n)
        if level >= 1:
            col[k + "first"] = mn(ids, n, ts.astype("f"))
            col[k + "first"] = t - col[k + "first"]
            col[k + "span"] = col[k + "first"] - col[k + "lag"]
            col[k + "avg"] = cnt(ids, n, t - ts) / tot.clip(1)
            col[k + "pace"] = tot / (col[k + "first"] + 30)
        if level >= 2:
            # counts in distinct days or months
            for win in (1, 28, 91):
                code = ids.astype("int64") + (n + 1) * np.floor((t - ts) / win).astype("int64")
                uniq, sz = np.unique(code, return_counts=True)
                col[k + "period" + str(win)] = cnt(uniq % (n + 1), n)
                col[k + "busy" + str(win)] = mx(uniq % (n + 1), n, sz)
            for w in (12, 140):
                col[k + "dec" + str(w)] = cnt(ids, n, np.exp((ts - t) / w))
            s = np.maximum(0, (t - ts).astype("f"))
            s = np.maximum(0.014, s)
            col[k + "inv"] = cnt(ids, n, s**-0.65)
            if len(ts):
                j = np.argsort(ids, kind="stable")
                cnts = np.bincount(ids, minlength=n + 1)[:n]
                end = cnts.cumsum() - 1
                for off in [1, 3, 8]:
                    col[k + "prev" + str(off)] = np.where(
                        cnts > off, t - ts[j[(end - off).clip(0)]], np.nan
                    ).astype("f")
        return last

    def features(self):
        g = self.g
        m = self.m
        n = self.n
        t = self.t
        U = self.U
        P = self.P
        i = self.pt
        p = np.arange(i)
        q = p[g.type[:i] == 1]
        a = p[g.type[:i] == 2]
        own = g.owner
        par = g.par
        root = g.root
        PA = (t - g.pt).astype("f")
        UA = (t - g.ut).astype("f")
        P["age"] = PA
        U["age"] = UA
        win = [1, 3, 7, 14, 30, 60, 91, 182, 365, 730]
        sh = [7, 30, 91, 365]
        self.stream("post", own[:i], g.pt[:i], win, level=2)
        for j, k in [(q, "q"), (a, "ans")]:
            self.stream(k, own[j], g.pt[j], sh, level=1)
        self.stream("answer", par[a], g.pt[a], win, "p", 1)
        lastp = np.full(n + 1, m)
        lastp[own[:i]] = p
        lastp = lastp[:n]
        U["lastkind"] = lookup(g.type, lastp)
        U["joinedToPost"] = UA - U["postfirst"]
        U["latency"] = UA - U["postlag"]
        # time from each answer to its question, and to first response
        ageto = np.where(g.first < i, lookup(g.pt, g.first) - g.pt, np.nan)
        P["response"] = ageto.astype("f")
        P["selfans"] = cnt(par[a], m, (lookup(own, par[a]) == own[a]))
        U["qanswered"] = cnt(own[q], n, P["answer"][q] > 0)
        U["save_latency"] = mx(own[q], n, ageto[q])
        U["slowreply"] = mx(own[a], n, g.pt[a] - lookup(g.pt, par[a]))
        # comments, replies and edits
        ci = np.searchsorted(g.ct, t, "right")
        ct = g.ct[:ci]
        cu = g.cu[:ci]
        cp = g.cp[:ci]
        co = lookup(own, cp, n).astype("i")
        me = co == cu
        uid = lookup(own, lookup(root, cp, m).astype("i"), n).astype("i")
        lc = self.stream("comment", cu, ct, win, level=2)
        self.stream("owncomment", cu[me], ct[me], sh)
        self.stream("elsecomment", cu[~me], ct[~me], sh)
        self.stream("feedback", co[~me], ct[~me], sh, level=1)
        self.stream("threadcomm", uid, ct, sh)
        self.stream("comm", cp, ct, win, "p", 1)
        self.stream("aComm", lookup(par, cp, m).astype("i"), ct, sh, "p")
        U["postcomm"] = U["postlag"] - U["commentlag"]
        U["feedbackGap"] = U["commentlag"] - U["feedbacklag"]
        U["replyGap"] = U["owncommentlag"] - U["feedbacklag"]
        for j in [0, 1, 2, 6, 7, 8, 9, 10]:
            uu = g.ctf[:ci, j]
            U["cmean" + str(j)] = cnt(cu, n, uu) / U["comment"].clip(1)
            U["clast" + str(j)] = np.where(lc >= 0, uu[lc], np.nan)
        hi = np.searchsorted(g.ht, t, "right")
        hp = g.hp[:hi]
        hu = g.hu[:hi]
        ht = g.ht[:hi]
        hk = g.hkind[:hi]
        ho = lookup(own, hp, n).astype("i")
        edit = (hk >= 4) & (hk <= 9)
        other = edit & (ho != hu)
        self.stream("edit", hu[edit], ht[edit], sh, level=1)
        self.stream("edOther", hu[other], ht[other], sh)
        self.stream("edited", ho[other], ht[other], sh)
        self.stream("edit", hp[edit], ht[edit], sh, "p", 1)
        self.stream("close", hp[hk == 10], ht[hk == 10], [91], "p")
        self.stream("close", ho[hk == 10], ht[hk == 10], [91])
        for j, k in enumerate(["title", "body", "tags"]):
            mask = np.isin(hk, [1 + j, 4 + j, 7 + j])
            last = np.full(m + 1, -1)
            last[hp[mask]] = np.flatnonzero(mask)
            last = last[:m]
            if k == "body":
                z = np.abs(g.hsig[last] - g.pbody)
                P["diffbody"] = z[:, 0]
                P["fracdiff"] = z[:, 0] / (1 + g.pbody[:, 0])
                P["changed"] = (z[:, 2] > 0).astype("f")
                P["diffWord"] = z[:, 1]
            else:
                P["diff" + k] = g.hdiff[last].astype("f")
        P["diff"] = P["diffbody"] + P["difftitle"] + P["difftags"]
        li = np.searchsorted(g.lt, t, "right")
        self.stream("linked", g.link[:li], g.lt[:li], sh, "p", 1)
        self.stream("relate", g.fr[:li], g.lt[:li], sh, "p")
        # Votes and incoming reputation
        vi = np.searchsorted(g.vt, t, "right")
        vp = g.vp[:vi]
        vu = g.vu[:vi]
        vk = g.vk[:vi]
        vt = g.vt[:vi]
        vo = lookup(own, vp, n).astype("i")
        vr = lookup(par, vp, m).astype("i")
        aq = lookup(g.type, vp, 0) == 1
        up = vk == 2
        acc = vk == 1
        self.stream("voted", vu, vt, sh)
        for mask, k in [
            (up, "up"),
            (vk == 3, "down"),
            (acc, "accept"),
            (vk == 9, "award"),
            (vk == 15, "attention"),
        ]:
            self.stream(k, vo[mask], vt[mask], win if k == "up" else [30, 91], level=1 if k == "up" else 0)
            self.stream(k, vp[mask], vt[mask], win if k == "up" else [30, 91], "p", 2 if k == "up" else 0)
        for mask, k in [(up & aq, "qup"), (up & ~aq, "aup")]:
            self.stream(k, vo[mask], vt[mask], sh, level=1)
        for mask, k in [(up, "ansup"), (acc, "chosen"), (vk == 3, "ansdown")]:
            self.stream(
                k, vr[mask], vt[mask], win if k == "ansup" else [91, 365], "p", 2 if k == "ansup" else 0
            )
        # Accepting an answer is also a sign of activity on the part of the asker.
        self.stream("accepts", lookup(own, vr[acc], n).astype("i"), vt[acc], sh)
        self.stream("replied", lookup(own, par[a], n).astype("i"), g.pt[a], sh, level=1)
        self.stream("threadup", lookup(own, vr[up], n).astype("i"), vt[up], sh, level=1)

        # merged activity sequence
        def merged(k, ids, times, level):
            tid = np.concatenate(times)
            o = np.argsort(tid, kind="stable")
            self.stream(k, np.concatenate(ids)[o], tid[o], win, level=level)

        um = vu != n
        merged("all", [own[:i], cu, vu[um]], [g.pt[:i], ct, vt[um]], 2)
        merged("direct", [own[:i], cu, hu[edit]], [g.pt[:i], ct, ht[edit]], 1)
        U["joinlat"] = UA - U["allfirst"]
        U["lagrel"] = U["alllag"] / (UA + 0.01)
        U["frprev"] = (U["all"] - U["allw91"]) / (U["all"] + 1)
        U["novel"] = UA - U["alllag"]
        U["pactive"] = U["allperiod91"] / (1 + U["allfirst"] / 91)
        # Vote dynamics, score thresholds
        for k in ["up", "ansup"]:
            P[k + "rate"] = P[k] / (PA.clip(0) + 45)
            P[k + "freq"] = P[k] / (P[k + "first"] + 45)
            for w in (7, 30, 91, 365):
                P[k + "sh" + str(w)] = (P[k + "w" + str(w)]) / (P[k] + 1)
            for j in range(1, 6):
                sub = up & (vt > t - 91 * (j + 1)) & (vt <= t - 91 * j)
                P[k + "quarter" + str(j)] = cnt((vp if k == "up" else vr)[sub], m)
        P["score"] = P["up"] - P["down"]
        P["ups"] = P["ansup"] + P["up"]
        P["upFrac"] = P["up"] / (P["ups"] + 1)
        P["ansbest"] = mx(par[a], m, P["up"][a])
        P["ansbest91"] = mx(par[a], m, P["upw91"][a])
        P["lastact"] = np.fmin(P["editlag"], np.fmin(P["commlag"], P["answerlag"]))
        P["uv"] = P["ups"] / (1 + P["answer"])
        P["recrate"] = P["upw91"] / np.minimum(PA.clip(0) + 3, 91)
        P["trend"] = (P["upw91"] + 0.3) / ((P["upw365"] + 1) * 0.25)
        P["trendA"] = (P["ansupw91"] + 0.3) / ((P["ansupw365"] + 1) * 0.25)
        # first tag prominence
        tags = g.tagg[q]
        tn = tags.max() + 1
        nt = cnt(tags, tn)
        for k, vals in [
            ("freq", None),
            ("tr", PA[q] < 91),
            ("up", P["up"][q]),
            ("a", P["answer"][q]),
            ("r", P["upw91"][q]),
            ("ar", P["ansupw91"][q]),
        ]:
            field = cnt(tags, tn, vals)
            P["topic" + k] = (field if k == "freq" else field / nt.clip(1))[g.tagg.clip(max=tn - 1)]
        P["dow"] = (g.pt.astype("i") + 4) % 7
        P["hour"] = g.pt % 1
        for j, v in enumerate(g.tf.T):
            P["txt" + str(j)] = v
        # aggregate post statistics back to authors
        for k in [
            "up",
            "upw91",
            "upw365",
            "ansup",
            "ansupw91",
            "ansupw365",
            "score",
            "ups",
            "answer",
            "upfreq",
            "linked",
            "comm",
            "upFrac",
            "topica",
            "topicfreq",
            "topicr",
            "topicup",
            "response",
            "txt0",
            "txt10",
            "txt15",
            "txt20",
            "txt21",
            "txt22",
            "txt23",
            "txt25",
            "diff",
            "diffbody",
            "difftitle",
            "difftags",
            "changed",
            "fracdiff",
        ]:
            v = P[k]
            U["last_" + k] = lookup(v, lastp)
            U["max_" + k] = mx(own[:i], n, v[:i])
            U["avg_" + k] = cnt(own[:i], n, v[:i]) / (U["post"].clip(1))
        score = P["score"]
        best = mx(own[:i], n, score[:i])
        U["best"] = best
        for k, r in [("q", q), ("a", a)]:
            U[k + "Score"] = mx(own[r], n, score[r])
            U[k + "Up"] = mx(own[r], n, P["up"][r])
            U[k + "Positive"] = cnt(own[r], n, score[r] > 0)
            U[k + "recent"] = mx(own[r], n, P["upw91"][r])
        thr = np.where(score < 1, 1, np.where(score < 10, 10, np.where(score < 25, 25, 100)))
        dist = thr - score
        U["dist"] = mn(own[:i], n, dist[:i])
        U["next"] = mx(own[:i], n, (P["upw91"][:i] + 0.1) / np.clip(dist[:i], 0.01, None))
        for threshold in (0, 1, 5, 7, 8, 9, 10, 23, 24, 25, 50, 100):
            U["posts" + str(threshold)] = cnt(own[:i], n, score[:i] >= threshold)
        for threshold in (10, 25, 100):
            sel = score[:i] < threshold
            U["t" + str(threshold)] = mn(own[p[sel]], n, threshold - score[p[sel]])
        # Badges: individual milestones, age since each, total, class, how close
        # the user is to a score or reputation threshold.
        bi = np.searchsorted(g.bt, t, "right")
        bu = g.bu[:bi]
        bt = g.bt[:bi]
        bn = g.bn[:bi]
        self.stream("badge", bu, bt, win, level=2)
        for j in [1, 2, 3]:
            mk = g.bc[:bi] == j
            self.stream("class" + str(j), bu[mk], bt[mk], sh)
        for b in [
            "Student",
            "Supporter",
            "Editor",
            "Scholar",
            "Popular Question",
            "Notable Question",
            "Famous Question",
            "Nice Question",
            "Nice Answer",
            "Teacher",
            "Enlightened",
            "Revival",
            "Yearling",
            "Commentator",
            "Autobiographer",
            "Critic",
            "Informed",
            "Curious",
            "Enthusiast",
            "Good Answer",
            "Good Question",
            "Tumbleweed",
            "Custodian",
            "Citizen Patrol",
        ]:
            mask = bn == b
            self.stream(b.replace(" ", ""), bu[mask], bt[mask], [])
        act = np.isin(
            bn,
            [
                "Editor",
                "Enthusiast",
                "Supporter",
                "Critic",
                "Informed",
                "Scholar",
                "Autobiographer",
                "Commentator",
                "Custodian",
                "Citizen Patrol",
                "Analytical",
                "Proofreader",
                "Organizer",
                "Promoter",
            ],
        )
        self.stream("earned", bu[act], bt[act], win, level=1)
        merged("live", [own[:i], cu, hu[edit], bu[act]], [g.pt[:i], ct, ht[edit], bt[act]], 2)
        U["join2live"] = UA - U["livefirst"]
        U["diff"] = U["livelag"] - U["alllag"]
        U["lagper"] = U["livelag"] / (UA + 0.01)
        U["notification"] = np.fmin(U["feedbacklag"], U["repliedlag"]) - U["livelag"]
        U["notified"] = np.fmin(U["badgelag"], U["uplag"]) - U["livelag"]
        U["popremain"] = U["q"] - U["PopularQuestion"]
        U["notremain"] = U["PopularQuestion"] - U["NotableQuestion"]
        U["noNice"] = U["posts10"] - U["NiceQuestion"] - U["NiceAnswer"]
        U["year"] = np.floor(UA / 365.25)
        U["anniv"] = (U["year"] + 1) * 365.25 - UA
        U["yr_ready"] = U["anniv"] <= 91
        U["yrel"] = U["Yearling"] - U["year"]
        U["yrelfuture"] = U["yrel"] - U["yr_ready"]
        U["sinceyr"] = 365.25 - U["Yearlinglag"]
        rep = 1 + U["up"] * 10 + U["accept"] * 15 - 2 * U["down"] + 2 * U["accepts"] + U["edOther"] * 2
        if t < numdate(pd.Timestamp("2019-11-14")):
            rep = rep - 5 * U["qup"]
        U["rep"] = rep
        U["repgain"] = U["upw91"] * 10 + U["acceptw91"] * 15 - 2 * U["downw91"]
        U["needrep"] = (U["Yearling"] + 1) * 200 - rep
        U["repleft"] = U["needrep"] / (U["repgain"].clip(0) + 1)
        U["prerep"] = rep - 200 * U["Yearling"]
        U["bonus_need"] = U["needrep"] - 100
        U["annrep"] = rep - 200 * (U["year"] + 1)
        U["yrExp"] = (U["year"] + U["yr_ready"] - U["Yearling"]).clip(0)
        U["due"] = np.where(U["yrExp"] > 0, U["needrep"], 5000)
        U["badgerate"] = U["badge"] / (UA + 45).clip(1)
        U["otherrate"] = U["badge"] / (1 + U["post"])
        U["stab"] = U["liveperiod1"] / (U["livefirst"] + 1)
        # account number is the network-wide id; estimate how old that
        # account already was at sign-up from local contemporaries
        account = g.uc
        approx = np.maximum.accumulate(np.nan_to_num(account).clip(0))
        U["existing"] = approx - account
        U["existing_ratio"] = account / (1 + approx)
        U["netage"] = g.ut - g.ut[np.searchsorted(approx, np.nan_to_num(account)).clip(max=n - 1)]
        for k, u in g.us.items():
            U[k] = u.to_numpy()
        U["bioNotYet"] = U["bio"] * (1 - U["Autobiographer"])
        U["postr"] = U["post"] / (UA + 90).clip(1)
        U["qrate"] = U["q"] / (1 + U["post"])
        U["goodness"] = U["up"] / (1 + U["post"])
        U["rategain"] = U["upw91"] / (1 + U["up"])
        U["qratio"] = U["qup"] / (1 + U["q"])
        U["ageOfUp"] = U["upfirst"] - U["uplag"]
        for k in [
            "age",
            "post",
            "ans",
            "q",
            "up",
            "upw91",
            "aup",
            "qup",
            "badge",
            "badgefirst",
            "PopularQuestion",
            "NotableQuestion",
            "NiceAnswer",
            "NiceQuestion",
            "best",
            "rep",
            "comment",
            "goodness",
            "qratio",
            "qrate",
            "existing_ratio",
            "netage",
        ]:
            P["usr" + k] = lookup(U[k], own)
        return self


def make(db):
    rng = np.random.default_rng(SEED)
    path = db.cache
    days = sorted(
        set(list(range(91, 91 * 22, 91)) + [119, 150, 210, 241, 301, 345, 484, 665, 975]), reverse=True
    ) + [0]
    fmeta = path / "meta.json"
    if fmeta.exists() and DEV:
        return json.loads(fmeta.read_text())
    g = Graph(db)
    meta = {}
    for offset in days:
        t = numdate(db.cut) - offset
        s = Snapshot(g, t).features()
        u = np.arange(s.ut)
        p = np.where(g.question[: s.pt] & ((g.owner[: s.pt] != g.n) if offset else True))[0]
        if offset:
            # Deliberately sample by history, not future response
            u = u[(s.U["all"][u] > 0) | (rng.random(len(u)) < 0.32)]
            p = p[
                (s.P["age"][p] < 100)
                | (s.P["ups"][p] >= 6)
                | (s.P["upw365"][p] >= 1)
                | (rng.random(len(p)) < 0.28)
            ]
        names = {}
        for k, table, ids in [("u", s.U, u), ("p", s.P, p)]:
            names[k] = list(table)
            arr = np.asfortranarray(np.stack([v[ids].astype("f") for v in table.values()], axis=0).T)
            np.save(path / f"{k}{offset}.npy", arr)
            del arr
        meta["features"] = names
        if offset:

            def fut(time):
                return slice(np.searchsorted(time, t, "right"), np.searchsorted(time, t + 91, "right"))

            a = fut(g.vt)
            up = cnt(g.vp[a][g.vk[a] == 2], g.m)[p]
            engage = cnt(g.owner[fut(g.pt)], g.n) + cnt(g.cu[fut(g.ct)], g.n) + cnt(g.vu[a], g.n)
            badge = cnt(g.bu[fut(g.bt)], g.n)
            np.savez(
                path / f"labels{offset}.npz",
                vote=up,
                badge=(badge[u] > 0).astype("f"),
                engage=(engage[u] > 0).astype("f"),
                eligible=(s.U["all"][u] > 0),
            )
        else:
            np.savez(path / "map.npz", p=p, u=u)
        log("stack day", offset, len(u), len(p))
        del s
    meta["days"] = days[:-1]
    fmeta.write_text(json.dumps(meta))
    return meta


def assemble(db, meta, task):
    which = "p" if task == "post-votes" else "u"
    col = "badge" if task == "user-badge" else ("engage" if task == "user-engagement" else "vote")
    data = []
    weights = []
    ys = []
    names = meta["features"][which]
    for offset in meta["days"]:
        date = db.cut - TD(days=offset)
        fn = db.cache / f"{which}{offset}.npy"
        if (
            task == "user-badge"
            and date < pd.Timestamp("2019-11-16")
            and date + TD(days=91) > pd.Timestamp("2019-11-12")
        ):
            continue
        with np.load(db.cache / f"labels{offset}.npz") as f:
            y = f[col]
            sel = f["eligible"] if task == "user-engagement" else None
        arr = np.load(fn, mmap_mode="r")
        w = np.exp(-offset / (1050 if col == "badge" else 1500))
        if offset < 305:
            w *= 0.62
        if sel is not None:
            y = y[sel]
        weights.append(np.full(len(y), w, "f"))
        ys.append(y)
        data.append((arr, sel))
    weights = np.concatenate(weights)
    weights /= weights.mean()
    y = np.concatenate(ys)
    x = np.empty((len(y), len(names)), dtype="f", order="F")
    offset = 0
    for arr, sel in data:
        n = len(arr) if sel is None else sel.sum()
        x[offset : offset + n] = arr if sel is None else arr.T[:, sel].T
        offset += n
    z = np.load(db.cache / f"{which}0.npy")
    log(task, x.shape, z.shape)
    ids = np.load(db.cache / "map.npz")[which]
    key = {"badge": "UserId", "engage": "OwnerUserId", "vote": "PostId"}[col]
    q = db.query(task)[key].to_numpy(dtype=int)
    mapping = pd.Index(ids).get_indexer(q)
    return x, y, z, weights, names, mapping


def user_model(db, meta, task):
    x, y, z, w, feat, ii = assemble(db, meta, task)
    tv = db.y(task)

    def evaluate(p, name):
        score(task, tv, p[ii], name)

    preds = []
    for i, (depth, n, lr) in enumerate([(7, 620, 0.083), (6, 850, 0.074), (8, 440, 0.091)]):
        p = cat(
            x,
            y,
            z,
            d=depth,
            n=n,
            lr=lr,
            w=w if i != 1 else None,
            gpu=True,
            seed=30 + i,
            l2=3 if i == 0 else 2,
            imp=feat if i == 0 else False,
            border_count=96,
        )
        evaluate(p, "cat" + str(depth))
        preds.append(p)
    p1 = np.mean(preds, 0)
    evaluate(p1, "cat")
    p2 = xgb_model(x, y, z, n=420, d=6, lr=0.077, w=w, ff=0.55, mcs=24)
    evaluate(p2, "xgb")
    p3 = lgb(x, y, z, n=350, lr=0.066, leaves=46, mcs=150, ff=0.67, lambda_l2=2, w=w, max_bin=127)
    evaluate(p3, "lgb")
    p = 0.48 * p1 + 0.22 * p2 + 0.30 * p3
    import tensor

    pn = tensor.binary(x, y, z, weights=w, epochs=9, nmodels=3, batch=4096, peak=0.0028, drop=0.37)
    p = 0.77 * p + 0.23 * pn
    if task == "user-badge":
        # Many accounts have never posted, commented or cast a visible
        # vote. Fit this lower base-rate population separately as well.
        from subscriber import infer

        del x, z
        gc.collect()
        keys, specialist = infer(db)
        loc = pd.Index(np.load(db.cache / "map.npz")["u"]).get_indexer(keys)
        assert (loc >= 0).all()
        p[loc] = expit(0.4 * logit(p[loc]) + 0.6 * logit(specialist))
        evaluate(p, "with profile model")
    db.emit(task, np.where(ii >= 0, p[ii], 0.015))


def vote_net(x, y, z, w):
    import tensor
    import torch

    F = torch.nn.functional
    out = []
    label = np.stack([y, w], axis=1)
    th = tensor.clean(np.arange(8))

    def loss(p, label):
        y, weight = label.unbind(dim=1)
        ld = F.binary_cross_entropy_with_logits(p[:, 0:8], (y[:, None] > th).float(), reduction="none").sum(1)
        reg = (p[:, 8] - y.log1p()) ** 2
        return (weight * (ld + 1.5 * reg)).mean()

    for i in range(3):
        a, b = tensor.encode(x, z, seed=56 + i, mode=["both", "rank", "log"][i])
        pred = tensor.fit(
            a,
            label,
            b,
            loss,
            9,
            epochs=10,
            dims=(512, 256, 192),
            drop=0.25,
            batch=4096,
            seed=123 + i,
            peak=0.003,
            pdrop=0.02,
            select=[5, 8],
        )
        del a, b
        torch.cuda.empty_cache()
        out.append(np.mean(pred[-2:], 0))
    return np.mean(out, 0)


def vote_model(db, meta):
    task = "post-votes"
    x, y, z, w, feat, ii = assemble(db, meta, task)
    tv = db.y(task)

    def evaluate(p, name):
        score(task, tv, p[ii], name)

    def train(label, d=6, loss=None, seed=0, n=380, l2=3):
        return cat(
            x,
            label,
            z,
            cls=loss is None,
            n=n,
            lr=0.081,
            d=d,
            l2=l2,
            loss=loss,
            w=w,
            seed=seed,
            gpu=True,
            border_count=96,
            imp=feat if seed == 0 else False,
        )

    # Use both the probability of at least one vote, and regression in
    # log-count space which is close to the median for larger counts.
    anyp = train(y > 0)
    reg = train(np.log1p(y), 6, "RMSE", seed=4, n=475)
    reg2 = train(np.log1p(y), 7, "RMSE", seed=5, n=340)
    reg3 = train(np.log1p(y), 5, "RMSE", seed=6, n=565)
    mu = (reg + reg2 + reg3) / 3
    evaluate(np.maximum(0, np.round(np.expm1(mu))), "log")
    v = vote_net(x, y, z, w)
    level = np.expm1(0.56 * mu + 0.44 * v[:, 8])
    pred = np.maximum(0, np.round(level))
    evaluate(pred, "regression")
    prob = 0.55 * anyp + 0.45 * expit(v[:, 0])
    prob = 0.58 * prob + 0.42 * np.minimum(1, level)
    pred = np.where(prob > 0.5, np.maximum(1, pred), 0)
    db.emit(task, np.where(ii >= 0, pred[ii], 0.0))


def main():
    db = Data("stack")
    meta = make(db)
    for task in ("user-engagement", "user-badge"):
        user_model(db, meta, task)
        gc.collect()
    vote_model(db, meta)
    if not DEV:
        for p in db.cache.glob("*"):
            p.unlink()


if __name__ == "__main__":
    main()
