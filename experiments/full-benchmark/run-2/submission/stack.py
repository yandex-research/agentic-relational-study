"""Stack Exchange: forecast post popularity, badges, and return of contributors."""

import numpy as np
import polars as pl
from core import cat, lgb, log, mat

c = pl.col


def clean(d):
    user = d.db("users").rename({"Id": "uid", "CreationDate": "date"}).sort("uid")
    # AccountId is network-wide. Approximate the age of the network account
    # when this user joined this site with previous signups' ids.
    a = c("AccountId")
    ds = c("DisplayName")
    about = c("AboutMe")
    loc = c("Location")
    url = c("WebsiteUrl")
    user = user.select(
        "uid",
        "date",
        a,
        (a.rolling_max(60, min_samples=2) - a).alias("netgap"),
        (a.rolling_max(600, min_samples=3) - a).alias("netgap2"),
        (a / (1 + a.rolling_max(80, min_samples=2))).alias("netratio"),
        c("date").dt.hour().alias("u_hour"),
        c("date").dt.weekday().alias("u_day"),
        ds.str.len_chars().alias("namelen"),
        ds.str.contains("(?i)^user[0-9]+$").alias("anon"),
        ds.str.contains(" ").alias("space"),
        ds.str.count_matches("[0-9]").alias("digits"),
        ds.str.count_matches("[A-Z]").alias("caps"),
        loc.str.len_chars().alias("loclen"),
        url.str.len_chars().alias("weblen"),
        url.str.contains("github").alias("git"),
        about.str.len_chars().alias("about"),
        about.str.count_matches("<a").alias("aboutlinks"),
        about.str.count_matches("<p>").alias("pars"),
        about.str.contains("(?i)statistics|statistician|mathematic|bayes").alias("stats"),
        about.str.contains("(?i)machine learning|data scien|analytics").alias("ml"),
        about.str.contains("(?i)student|ph\\.?d|universit|research").alias("acad"),
    )
    post = (
        d.db("posts")
        .rename(
            {
                "Id": "pid",
                "CreationDate": "date",
                "OwnerUserId": "uid",
                "ParentId": "parent",
                "PostTypeId": "type",
            }
        )
        .sort("pid")
    )
    body = c("Body")
    title = c("Title")
    tags = c("Tags")
    post = post.select(
        "pid",
        "date",
        "uid",
        "type",
        "parent",
        "Title",
        "Tags",
        pl.coalesce("parent", "pid").alias("qid"),
        (c("type") == 1).alias("isq"),
        (c("type") == 2).alias("isa"),
        c("date").dt.hour().alias("phour"),
        c("date").dt.weekday().alias("pday"),
        (c("ContentLicense") == "CC BY-SA 4.0").alias("cc4"),
        body.str.len_chars().alias("blen"),
        body.str.count_matches("\\$").alias("dollar"),
        body.str.count_matches("\\?").alias("queries"),
        body.str.count_matches("<p>").alias("par"),
        body.str.count_matches("<a").alias("links"),
        body.str.count_matches("<code>").alias("code"),
        body.str.count_matches("<img").alias("pics"),
        body.str.count_matches("(?i)thank|please|sorry").alias("polite"),
        title.str.len_chars().alias("tlen"),
        title.str.count_matches("\\?").alias("quest"),
        title.str.contains("(?i)^how").alias("how"),
        title.str.contains("(?i)^what|why|difference").alias("what"),
        tags.str.count_matches("<").alias("ntags"),
        tags.str.extract("<([^>]*)>", 1).alias("tag"),
        tags.str.contains("<r>").alias("rtag"),
        tags.str.contains("self-study").alias("homework"),
    )
    votes = (
        d.db("votes")
        .rename({"PostId": "pid", "CreationDate": "date", "UserId": "uid", "VoteTypeId": "vt"})
        .drop("Id")
        .sort("date")
    )
    votes = votes.with_columns(
        (c("vt") == n).cast(pl.Int32).alias(k)
        for k, n in [("up", 2), ("dn", 3), ("acc", 1), ("bounty", 9)]
    )
    hist = (
        d.scan("postHistory")
        .select(
            c("PostId").alias("pid"),
            c("UserId").alias("uid"),
            c("PostHistoryTypeId").alias("ht"),
            c("CreationDate").alias("date"),
            pl.when(c("PostHistoryTypeId").is_in([1, 3, 4, 6, 7, 9]))
            .then(c("Text"))
            .alias("content"),
        )
        .collect()
        .sort("date")
    )
    comm = (
        d.scan("comments")
        .select(
            c("PostId").alias("pid"),
            c("UserId").alias("uid"),
            c("CreationDate").alias("date"),
            c("Text").str.len_chars().alias("clen"),
            c("Text").str.contains("@").alias("reply"),
            c("Text").str.contains("\\?").alias("ask"),
        )
        .collect()
        .sort("date")
    )
    links = d.db("postLinks").rename(
        {"PostId": "pid", "CreationDate": "date", "RelatedPostId": "refid"}
    )
    badges = d.db("badges").rename({"UserId": "uid", "Date": "date"}).sort("date")
    return user, post, votes, hist, comm, links, badges


def window(tab, t):
    return tab.filter(c("date") <= t).with_columns(
        ago=((t - c("date")).dt.total_seconds() / 86400).cast(pl.Float32)
    )


def countfeats(prefix, ws=(7, 30, 91, 365), age="ago"):
    return [
        pl.len().alias(prefix),
        c(age).min().alias(prefix + "rec"),
        *[(c(age) < w).sum().alias(prefix + str(w)) for w in ws],
    ]


def post_features(u, p, v, h, co, l):
    # only include votes in question features once the post exists
    v = v.drop_nulls("pid").join(
        p.select("pid", "qid", c("ago").alias("page")), on="pid", maintain_order="left"
    )
    delta = c("page") - c("ago")
    va = v.group_by("pid").agg(
        c("up", "dn", "acc", "bounty").sum(),
        c("ago").min().alias("vote_rec"),
        c("ago").filter(c("up") == 1).min().alias("up_rec"),
        c("ago").filter(c("up") == 1).max().alias("up_first"),
        *[
            c("up").filter(c("ago") < w).sum().alias("up" + str(w))
            for w in [1, 7, 14, 30, 60, 91, 180, 365, 730]
        ],
        *[c("up").filter(delta > w).sum().alias("late" + str(w)) for w in [1, 7, 30, 90]],
        c("ago").filter(c("up") == 1).n_unique().alias("votedays"),
        *[(c("up") * (-c("ago") / w).exp()).sum().alias("up_ema" + str(w)) for w in [21, 120]],
        (c("vt") == 16).sum().alias("fav"),
    )
    pc = (
        co.join(p.select("pid", c("uid").alias("author")), on="pid", maintain_order="left")
        .group_by("pid")
        .agg(
            *countfeats("comments", (7, 91, 365)),
            c("uid").n_unique().alias("discuss"),
            (c("uid") == c("author")).sum().alias("owncomment"),
            (c("uid") == c("author")).last().alias("lastmine"),
            c("clen").mean().alias("clen"),
            c("ask").mean().alias("cask"),
        )
    )
    ph = h.group_by("pid").agg(
        c("uid").n_unique().alias("editors"),
        c("ago").min().alias("hrec"),
        (c("ht") == 5).sum().alias("edits"),
        (c("ht") == 10).sum().alias("closed"),
        (c("ht") == 6).sum().alias("tagedits"),
        (c("ht") == 50).sum().alias("review"),
        c("content").filter(c("ht").is_in([1, 4, 7])).last().alias("hstitle"),
        c("content").filter(c("ht").is_in([3, 6, 9])).last().alias("hstags"),
    )
    p = (
        p.join(va, on="pid", how="left")
        .join(pc, on="pid", how="left")
        .join(ph, on="pid", how="left")
    )
    fill = [
        "up",
        "dn",
        "acc",
        "bounty",
        "up1",
        "up7",
        "up14",
        "up30",
        "up60",
        "up91",
        "up180",
        "up365",
        "up730",
        "late1",
        "late7",
        "late30",
        "late90",
        "votedays",
        "up_ema21",
        "up_ema120",
        "fav",
        "comments",
        "comments91",
        "comments365",
    ]
    p = p.with_columns(
        c(fill).fill_null(0).cast(pl.Float32),
        (c("Title") != c("hstitle")).alias("title_diff"),
        (c("Tags") != c("hstags")).alias("tag_diff"),
    ).drop("Title", "Tags", "hstitle", "hstags")
    p = p.with_columns(
        (c("up") - c("dn")).alias("score"),
        (c("up") / ((c("ago") + 30) / 91)).alias("votevelocity"),
        (c("late7") / (c("ago") + 60) * 91).alias("latevelocity"),
        (c("late30") / (c("ago") + 10) * 91).alias("maturevel"),
        (c("up365") - c("up91")).alias("prior"),
        (c("up91") - c("up30")).alias("prior2"),
    )
    ans = (
        p.filter(c("isa"))
        .group_by("parent")
        .agg(
            *countfeats("answers", (7, 91, 365)),
            c("uid").n_unique().alias("answerers"),
            c("ago").max().alias("firstans"),
            c("acc").max().alias("accepted"),
            c("acc").sum().alias("accepts"),
            *[
                op.alias("ans_" + k + name)
                for k in [
                    "up",
                    "up7",
                    "up30",
                    "up91",
                    "up180",
                    "up365",
                    "late7",
                    "late30",
                    "comments",
                    "comments91",
                    "blen",
                    "votevelocity",
                    "latevelocity",
                    "fav",
                ]
                for name, op in [("", c(k).sum()), ("_max", c(k).max())]
            ],
            c("up_rec").min().alias("ans_up_rec"),
            c("commentsrec").min().alias("ans_crec"),
            c("dn").sum().alias("ans_dn"),
        )
    )
    q = p.filter(c("isq")).join(ans, left_on="pid", right_on="parent", how="left")
    for key, prefix in [("pid", "link"), ("refid", "ref")]:
        q = q.join(
            l.drop_nulls(key)
            .group_by(key)
            .agg(
                *countfeats(prefix, (91, 365)), (c("LinkTypeId") == 3).sum().alias(prefix + "dups")
            ),
            left_on="pid",
            right_on=key,
            how="left",
        )
    q = q.with_columns(
        (c("ago") - c("firstans")).alias("delay"),
        (c("late7") + c("ans_late7").fill_null(0)).alias("traffic"),
        (c("up91") + c("ans_up91").fill_null(0)).alias("traffic91"),
    )
    q = q.with_columns(
        (c("traffic") * 91 / (50 + c("ago"))).alias("trafvel"),
        (c("traffic91") / (c("ago").clip(0, 91) + 30) * 91).alias("trend"),
        pl.len().over("tag").alias("nt"),
        c("traffic91").mean().over("tag").alias("tag_rate"),
        c("traffic").mean().over("tag").alias("tag_hist"),
        (c("answers").fill_null(0) > 0).mean().over("tag").alias("tag_ans"),
    ).drop("tag")
    return p, q


BADGES = {
    "Student": "student",
    "Scholar": "scholar",
    "Teacher": "teacher",
    "Autobiographer": "bio",
    "Supporter": "support",
    "Editor": "editor",
    "Informed": "informed",
    "Critic": "critic",
    "Commentator": "commentator",
    "Yearling": "year",
    "Popular Question": "pop",
    "Notable Question": "note",
    "Famous Question": "famous",
    "Nice Answer": "nicea",
    "Nice Question": "niceq",
    "Tumbleweed": "tumble",
    "Enthusiast": "enth",
    "Curious": "curious",
    "Caucus": "caucus",
}


def user_features(u, p, q, v, h, co, b, t):
    nome = c("Name")
    b = b.with_columns(
        nome.is_in(
            [
                "Popular Question",
                "Famous Question",
                "Notable Question",
                "Yearling",
                "Nice Question",
                "Nice Answer",
                "Good Question",
                "Good Answer",
                "Great Question",
                "Great Answer",
                "Announcer",
                "Booster",
                "Publicist",
                "Necromancer",
                "Tumbleweed",
            ]
        ).alias("passive")
    )
    ba = b.group_by("uid").agg(
        *countfeats("badge", (1, 7, 30, 91, 180, 365)),
        nome.n_unique().alias("kinds"),
        (~c("passive")).sum().alias("acts"),
        c("ago").filter(~c("passive")).min().alias("actrec"),
        c("Class").min().alias("best"),
        (c("Class") == 2).sum().alias("silver"),
        c("ago").max().alias("firstbadge"),
        *[(nome == k).sum().alias(j) for k, j in BADGES.items()],
        *[
            c("ago").filter(nome == k).min().alias(j + "rec")
            for k, j in BADGES.items()
            if j
            in ["pop", "note", "famous", "year", "support", "editor", "student", "informed", "bio"]
        ],
    )
    # User actions and their spacing. Most votes don't identify a voter.
    a = (
        pl.concat(
            [
                x.select("uid", "ago", "date", "pid", pl.lit(j).alias("kind"))
                for j, x in enumerate(
                    [p.filter(c("isq")), p.filter(~c("isq")), co, v.drop_nulls("uid")]
                )
            ]
        )
        .drop_nulls("uid")
        .sort("date")
    )
    ac = a.group_by("uid").agg(
        *countfeats("event", (1, 3, 7, 14, 30, 60, 91, 180, 365, 730)),
        c("ago").max().alias("first"),
        c("pid").n_unique().alias("touched"),
        c("kind").last().alias("lasttype"),
        c("kind").first().alias("firsttype"),
        c("kind").n_unique().alias("ntypes"),
        *[(c("ago") > k).sum().alias("before" + str(k)) for k in [91, 365]],
        *[(-c("ago") / w).exp().sum().alias("decay" + str(w)) for w in [30, 180]],
        *[
            op.alias("gap" + name)
            for name, op in [
                ("last", -c("ago").diff().last()),
                ("max", -c("ago").diff().min()),
                ("med", -c("ago").diff().median()),
                ("avg", -c("ago").diff().mean()),
            ]
        ],
        c("date").dt.date().n_unique().alias("days"),
        (c("ago") // 7).n_unique().alias("weeks"),
        (c("ago") // 30).n_unique().alias("mons"),
        (c("ago") // 91).n_unique().alias("quarters"),
        *[
            (c("ago") // 7).filter(c("ago") < w).n_unique().alias("weeks" + str(w))
            for w in [30, 91, 365]
        ],
        (c("date").dt.weekday() >= 6).mean().alias("weekend"),
    )
    auth = p.select("pid", c("uid").alias("auth"))
    cm = (
        co.join(auth, on="pid", how="left", maintain_order="left")
        .group_by("uid")
        .agg(
            *countfeats("comment", (7, 30, 91, 365)),
            c("clen").mean().alias("comlen"),
            c("ask").sum().alias("asks"),
            c("reply").sum().alias("replies"),
            (c("uid") != c("auth")).sum().alias("othercom"),
        )
    )
    edit = (
        h.filter(c("ht") > 3)
        .join(auth, on="pid", how="left")
        .group_by("uid")
        .agg(
            *countfeats("edit"),
            (c("uid") != c("auth")).sum().alias("otheredit"),
            c("ago").filter(c("uid") != c("auth")).min().alias("otherrec"),
        )
    )
    ag = p.group_by("uid").agg(
        *countfeats("post"),
        c("isq").sum().alias("qs"),
        c("isa").sum().alias("ans"),
        *[c("ago").filter(c(k)).min().alias(k + "_rec") for k in ["isq", "isa"]],
        *[
            op.alias(k + name)
            for k in [
                "up",
                "up7",
                "up30",
                "up91",
                "up365",
                "dn",
                "score",
                "acc",
                "bounty",
                "comments",
                "owncomment",
                "edits",
                "late7",
                "comments91",
                "fav",
            ]
            for name, op in [("_sum", c(k).sum()), ("_max", c(k).max())]
        ],
        *[c(k).min().alias(k + "_min") for k in ["up_rec", "vote_rec", "hrec", "commentsrec"]],
        *[
            c(k).mean().alias(k + "_avg")
            for k in [
                "blen",
                "ntags",
                "code",
                "pics",
                "polite",
                "par",
                "links",
                "dollar",
                "tlen",
                "cc4",
                "review",
                "phour",
                "pday",
                "closed",
                "tag_diff",
                "title_diff",
            ]
        ],
        *[c("score").filter(c("score") < k).max().alias("below" + str(k)) for k in [10, 25, 100]],
        *[(c("score") == k).sum().alias("at" + str(k)) for k in [0, 8, 9, 24]],
        *[c("score").filter(c(k)).max().alias(k + "_score") for k in ["isq", "isa"]],
        c("score").filter(c("isa") & (c("score") < 5)).max().alias("ans4"),
    )
    aq = q.group_by("uid").agg(
        c("ago").max().alias("oldq"),
        c("accepted").sum().alias("accepted_count"),
        c("tag_rate").mean().alias("tagrate"),
        c("answersrec").min().alias("latestanswer"),
        c("ans_up_rec").min().alias("latestansvote"),
        *[
            op.alias("q_" + k + s)
            for k in [
                "up",
                "up91",
                "traffic",
                "traffic91",
                "trafvel",
                "trend",
                "ans_up",
                "ans_late30",
                "ans_up91",
                "answers",
                "comments",
                "ref",
            ]
            for s, op in [("_sum", c(k).sum()), ("_max", c(k).max())]
        ],
    )
    u = u.rename({"ago": "age"}).drop("date")
    for tab in [ba, ac, cm, edit, ag, aq]:
        u = u.join(tab, on="uid", how="left")
    fill = [
        *BADGES.values(),
        "qs",
        "ans",
        "academic",
        "up_sum",
        "dn_sum",
        "acc_sum",
        "bounty_sum",
        "accepted_count",
        "badge",
        "post",
        "event",
        "comment",
        "at0",
        "owncomment_sum",
    ]
    u = u.with_columns(c([k for k in fill if k in u.columns]).fill_null(0).cast(pl.Float32))
    u = u.with_columns(
        (c("age") / 365.25).floor().alias("tenure"),
        (
            10 * c("up_sum")
            - 2 * c("dn_sum")
            + 15 * c("acc_sum")
            + 2 * c("accepted_count")
            + 50 * c("bounty_sum")
            + 1
        ).alias("rep"),
        (c("age") - c("first")).alias("delay"),
        (c("first") - c("eventrec")).alias("span"),
        (c("eventrec") / (c("gapavg") + 1)).alias("since"),
        (c("event") / (1 + c("age"))).alias("freq"),
        (c("event") / (1 + c("days"))).alias("daily"),
        (c("eventrec") - c("badgerec")).alias("recentbadge"),
        (c("eventrec") - c("actrec")).alias("recentact"),
        (c("eventrec") - c("commentsrec_min")).alias("recentcomment"),
        (c("eventrec") - c("latestanswer")).alias("recentanswer"),
        (c("eventrec") - c("editrec")).alias("recentedit"),
        (c("eventrec") - c("vote_rec_min")).alias("recentvote"),
        ((c("about") > 0) & (c("bio") == 0)).alias("couldbio"),
        ((c("qs") > 0) & (c("student") == 0)).alias("couldstudent"),
        ((c("ans") > 0) & (c("teacher") == 0)).alias("couldteacher"),
        ((c("qs") > 0) & (c("scholar") == 0)).alias("couldscholar"),
        (c("qs") - c("pop")).alias("canpop"),
        (c("pop") - c("note")).alias("cannote"),
        (c("note") - c("famous")).alias("canfamous"),
        (c("oldq") - c("poprec")).alias("tpop"),
        (c("oldq") - c("noterec")).alias("tnote"),
        (c("poprec") - c("noterec")).alias("timebetween"),
        (c("oldq") / (1 + (c("oldq") - c("poprec")).abs())).alias("pop_ratio"),
        (c("oldq") / (1 + (c("oldq") - c("noterec")).abs())).alias("note_ratio"),
    )
    # Yearling needs both a tenure anniversary and 200 reputation per badge.
    u = u.with_columns(
        (365.25 * (c("year") + 1) - c("age")).alias("anniv"),
        (c("tenure") - c("year")).alias("due"),
        (c("rep") - 200 * (1 + c("year"))).alias("excess"),
    )
    return u.with_columns(
        ((c("excess") >= 0) & c("anniv").is_between(-1, 91)).alias("likely_yearling"),
        ((c("excess") >= -100) & c("anniv").is_between(-1, 91)).alias("maybe_yearling"),
        (c("excess") + c("up91_sum") * 10).alias("expected"),
        (c("excess") + c("up365_sum") * 2.5).alias("expected2"),
        (c("yearrec") - c("eventrec")).alias("yevdiff"),
        (c("tenure") * 200 - c("rep")).alias("threshold"),
        (c("qs") / c("post").clip(1, None)).alias("qprop"),
    )


def frame(t, src):
    u, p, v, h, co, l, b = [window(x, t) for x in src]
    p, q = post_features(u, p, v, h, co, l)
    us = user_features(u, p, q, v, h, co, b, t)
    q = (
        q.drop("date", "parent", "qid", "type", "isq", "isa")
        .join(
            us.select(
                "uid",
                "age",
                "event",
                "badge",
                "rep",
                "qs",
                "ans",
                "eventrec",
                "pop",
                "note",
                "about",
                "first",
                "post",
                "student",
                "support",
                "anon",
                "netgap",
                "edit",
                "actrec",
            ),
            on="uid",
            how="left",
            suffix="_owner",
        )
        .drop("uid")
    )
    return us, q


def frames(d):
    tasks = ["user-badge", "user-engagement", "post-votes"]
    labels = [d.train(k) for k in tasks]
    ts = sorted(t for t in labels[0]["timestamp"].unique().to_list() if t.year >= 2016)
    src = clean(d)
    log("loaded")
    rng = np.random.default_rng(42)
    for t in [d.cut] + ts[::-1]:
        u, q = frame(t, src)
        for j, k in enumerate(tasks):
            idk = ["UserId", "OwnerUserId", "PostId"][j]
            key = "uid" if j < 2 else "pid"
            df = u if j < 2 else q
            y = d.query(k) if t == d.cut else labels[j].filter(c("timestamp") == t)
            snap = (
                y.rename({idk: key})
                .drop("timestamp")
                .join(df, on=key, how="left", maintain_order="left")
            )
            if t != d.cut and j == 0:
                # lighter, target-independent sampling of inactive profiles
                snap = snap.filter(
                    (c("post") > 0) | (c("event") > 0) | pl.Series(rng.random(snap.height) < 0.4)
                )
            cols = [col for col in df.columns if col != key]
            yield k, t, mat(snap, cols), None if t == d.cut else snap[y.columns[-1]].to_numpy()
        log("snapshot", t, u.shape, q.shape)


def stackframes(d):
    xx = {}
    zz = {}
    yy = {}
    ww = {}
    for k, t, x, y in frames(d):
        if y is None:
            zz[k] = x
        else:
            xx.setdefault(k, []).append(x)
            yy.setdefault(k, []).append(y)
            ww.setdefault(k, []).append(np.full(len(y), 2 ** (-(d.cut - t).days / 970), np.float32))
    for k in xx:
        x = np.asfortranarray(np.concatenate(xx[k]))
        xx[k] = None
        w = np.concatenate(ww[k])
        w /= w.mean()
        y = np.concatenate(yy[k])
        z = zz[k]
        yield k, x, y, z, w
        del x


def post_predict(x, y, z, w):
    # Model the first step of the conditional CDF explicitly. Pool the
    # estimates of higher tail probabilities through an overdispersed
    # count distribution; there are very few very high-vote questions.
    from scipy.stats import nbinom

    hit = [
        cat(x, y > 0, z, n=320, depth=6, lr=0.075, weight=w, seed=i + 1, gpu=True) for i in range(2)
    ]
    hit.append(lgb(x, y > 0, z, n=160, lr=0.06, weight=w, leaves=23, min_data_in_leaf=200))
    means = []
    for i in range(3):
        lograte = cat(
            x,
            y.clip(0, 40),
            z,
            loss="Poisson",
            gpu=True,
            n=400,
            lr=0.07,
            depth=6 + i,
            weight=w,
            seed=i,
        )
        means.append(np.exp(lograte))
    mu = np.mean(means, axis=0)
    r = 4.0
    tail = nbinom.ppf(0.5, r, r / (r + mu))
    return (np.mean(hit, axis=0) >= 0.50) + np.maximum(tail - 1, 0)


def run(d):
    for k, x, y, z, w in stackframes(d):
        log("fit", k, x.shape, z.shape)
        if k == "post-votes":
            p = post_predict(x, y, z, w)
        else:
            preds = []
            for i, depth in enumerate([6, 7, 8]):
                preds.append(
                    cat(
                        x,
                        y,
                        z,
                        n=[460, 390, 330][i],
                        lr=0.075,
                        depth=depth,
                        weight=w,
                        seed=12 + i,
                        gpu=True,
                        l2_leaf_reg=4,
                    )
                )
            preds.append(lgb(x, y, z, n=240, lr=0.052, weight=w, leaves=31, min_data_in_leaf=150))
            import torch
            from shop_nn import nn_predict

            mlp = nn_predict(
                k,
                np.nan_to_num(x, nan=-2.0),
                y,
                np.nan_to_num(z, nan=-2.0),
                w,
                ensemble=3,
                epochs=12,
            )
            torch.cuda.empty_cache()
            p = 0.65 * np.mean(preds, axis=0) + 0.35 * mlp
        d.save(k, p)
