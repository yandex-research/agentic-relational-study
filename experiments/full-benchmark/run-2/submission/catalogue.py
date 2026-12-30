"""Pre-release demand estimation via an author's back catalogue."""

from datetime import datetime

import numpy as np
import polars as pl
from core import cat, log

c = pl.col


def catalogue(d):
    p = d.db("product").sort("product_id")
    b = c("brand")
    ct = c("category")
    title = c("title")
    pr = c("price")
    desc = c("description")
    p = p.with_columns(
        b.str.to_lowercase()
        .str.replace_all("visit amazon's | page$", "")
        .str.strip_chars()
        .alias("author"),
        *[
            ct.list.get(i, null_on_oob=True)
            .str.replace_all("&amp;", "&")
            .fill_null("unknown")
            .alias("cat" + str(i))
            for i in [1, 2]
        ],
        title.str.replace_all(r"\(.*|:.*|,.*|\[.*", "")
        .str.strip_chars()
        .str.to_lowercase()
        .alias("short"),
    )
    p = p.with_columns(
        c(k).rank("dense").fill_null(0).alias(k + "id") for k in ["author", "cat1", "cat2", "short"]
    )
    words = [
        "new york times",
        "bestsell|best.sell",
        "award",
        "million",
        "editor",
        "mystery|thriller",
        "romance|love",
        "novel",
        "series",
        "fiction",
        "biograph",
        "children",
        "history",
        "hotel",
        "cook",
        "murder",
        "writer",
        "strong|powerful",
        "first|debut",
        "school|grade|student",
        "adventure",
        "science",
        "religio|christ",
        "christmas|santa",
        "humor|funny",
        "sequel|installment",
        "television|movie|film",
        "book ?(two|2|three|3)",
        "trilogy",
        "independent|self.published",
    ]
    p = p.with_columns(
        pl.concat_str([title, desc.str.slice(0, 2000)], separator=" ", ignore_nulls=True)
        .str.to_lowercase()
        .alias("doc")
    )
    static = p.select(
        "product_id",
        "price",
        "cat1id",
        "cat2id",
        ct.list.len().alias("depth"),
        ct.list.get(1, null_on_oob=True).str.contains("&amp;").alias("amp"),
        title.str.len_chars().alias("ntit"),
        b.str.len_chars().alias("nbr"),
        b.str.starts_with("Visit Amazon").alias("br_page"),
        desc.str.len_chars().alias("descr"),
        desc.str.count_matches("http").alias("url"),
        title.str.count_matches(r"\d").alias("numbers"),
        title.str.count_matches("[A-Z]").alias("upper"),
        title.str.contains("(?i)book|vol").alias("sequence"),
        title.str.contains("(?i)edition|audio|large print|hardcover").alias("ed"),
        title.str.contains("(?i)novel").alias("nov"),
        title.str.contains("(?i)life|love").alias("love"),
        title.str.contains(r"\(").alias("par"),
        title.str.contains(":").alias("two"),
        title.str.extract(r"(20[0-2]\d)", 1).cast(pl.Float32).alias("year"),
        (pr % 1).alias("pcent"),
        pr.median().over("cat1id").alias("base"),
        pl.len().over("price").alias("pcount"),
        pl.len().over("author").alias("volume"),
        pl.len().over("short").alias("copies"),
        pr.mean().over("author").alias("author_price"),
        (pr / (pr.median().over("author") + 0.2)).alias("aprice"),
        *[c("doc").str.contains(k).alias("word" + str(j)) for j, k in enumerate(words)],
    )
    keys = [p[k].to_numpy().astype("i") for k in ["authorid", "shortid", "cat1id"]]
    keys.extend(p["product_id"].to_numpy() // k for k in [32, 512])
    return static.select(pl.all().cast(pl.Float32)).to_numpy(order="c"), keys


def get_frames(d):
    static, keys = catalogue(d)
    n = len(static)
    key = "product_id"
    r = (
        d.scan("review")
        .select(key, c("review_time").dt.epoch("d").alias("t"), "rating", "verified")
        .collect()
        .sort("t")
    )
    ids = r[key].to_numpy().astype(np.int32)
    tm = r["t"].to_numpy().astype(np.int32)
    score = r["rating"].to_numpy()
    v = r["verified"].to_numpy()
    tr = d.train("item-ltv")
    ts = sorted(t for t in tr["timestamp"].unique().to_list() if t.year >= 2012)
    from scipy.sparse import csr_matrix

    # Per book 91-day counts and release velocity. Summaries of author,
    # prior editions and catalogue cohorts use only prior review events.
    cnt = np.zeros(n, dtype="f")
    star = cnt.copy()
    ver = cnt.copy()
    first = np.full(n, 10**6, dtype="i")
    last = -first.copy()
    prev = 0
    vmax = cnt.copy()
    firstq = cnt.copy()
    for t in ts + [d.cut]:
        day = (t - datetime(1970, 1, 1)).days
        j = np.searchsorted(tm, day, "right")
        ix = ids[prev:j]
        dd = tm[prev:j]
        np.minimum.at(first, ix, dd)
        np.maximum.at(last, ix, dd)
        fresh = dd - first[ix] < 91
        firstq += np.bincount(ix[fresh], minlength=n)
        cnt += np.bincount(ix, minlength=n)
        star += np.bincount(ix, weights=score[prev:j], minlength=n)
        ver += np.bincount(ix, weights=v[prev:j], minlength=n)
        idx = ids[np.searchsorted(tm, day - 91, "right") : j]
        cur = np.bincount(idx, minlength=n).astype("f")
        vmax = np.maximum(vmax, cur)
        prev = j
        age = np.where(cnt, day - first, -1)
        rec = np.where(cnt, day - last, -1)
        marked = t == d.cut
        frame = d.query("item-ltv") if marked else tr.filter(c("timestamp") == t)
        dest = frame[key].to_numpy().astype("i")
        sel = age[dest] <= 30
        dest = dest[sel]
        extra = [
            age[dest],
            rec[dest],
            cnt[dest],
            (star / np.maximum(cnt, 1))[dest],
            (ver / np.maximum(cnt, 1))[dest],
            np.full(len(dest), t.month),
        ]
        for days in [1, 3, 7, 14]:
            extra.append(
                np.bincount(ids[np.searchsorted(tm, day - days, "right") : j], minlength=n)[dest]
            )
        # Incidence matrices for the observed catalogue
        for i, k in enumerate(keys):
            gg = csr_matrix((np.ones(n, "f"), (k, np.arange(n))))

            def add(vector):
                extra.append(vector[k[dest]])

            ggcnt = gg @ cnt
            known = gg @ (cnt > 0)
            group = gg @ np.ones(n, "f")
            for v0 in [
                known,
                group,
                known / np.maximum(group, 1),
                ggcnt,
                ggcnt / np.maximum(known, 1),
                (gg @ star) / (ggcnt + 1),
                (gg @ ver) / (ggcnt + 1),
                gg @ cur,
                (gg @ cur) / (ggcnt + 1),
                gg @ firstq,
                (gg @ firstq) / (ggcnt + 1),
                gg @ (cur > 0),
                gg @ (cnt > 100),
                gg @ ((age < 180) & (age >= 0)),
            ]:
                add(v0)
            if i >= 2:
                continue
            for feat in [cnt, cur, vmax, firstq, cur / (age + 2)]:
                top = np.zeros(len(group), "f")
                np.maximum.at(top, k, feat)
                add(top)
                add(top / (ggcnt + 1))
            add((gg @ (firstq > 100)) / np.maximum(known, 1))
            add((gg @ (firstq**2)) / (gg @ firstq + 1))
            add((gg @ (cnt**2)) / (ggcnt + 1))
            add((gg @ (cur**2)) / (gg @ cur + 1))
        x = np.column_stack([static[dest]] + extra).astype("f")
        if marked:
            yield x, sel, None
        else:
            y = (frame["ltv"].to_numpy()[sel] / np.maximum(0.01, static[dest, 1])).round().clip(1)
            yield x, sel, y


def estimate(d):
    xs = []
    ys = []
    for x, sel, y in get_frames(d):
        if y is None:
            if not len(x):
                return sel, np.empty(0, dtype=np.float32)
            break
        xs.append(x)
        ys.append(y)
    xx = np.concatenate(xs)
    yy = np.log(np.concatenate(ys))
    ps = []
    log("catalogue", xx.shape)
    for i in range(4):
        ps.append(cat(xx, yy, x, loss="MAE", n=480, depth=6 + i % 3, lr=0.08, seed=i + 5))
    return sel, np.exp(np.mean(ps, axis=0))
