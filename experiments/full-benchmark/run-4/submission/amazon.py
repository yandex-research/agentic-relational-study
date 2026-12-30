"""Quarterly books forecasting. Shared history graph for both directions;
separate volume, retention and value objectives."""

import ctypes
import gc
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from common import DEV, TD, Data, cat, log, score

C = pl.col
BASE = pd.Timestamp("2008-01-01")


def when(t):
    return int((t - BASE).days)


def prepare(db):
    p = db.scan("product").collect().sort("product_id")
    u = db.scan("customer").sort("customer_id").collect()
    name = C("customer_name").fill_null("")
    tit = C("title")
    desc = C("description").fill_null("")
    br = C("brand")
    uf = u.select(
        name.str.len_chars().alias("namelen"),
        name.str.count_matches(" ").alias("spaces"),
        name.str.count_matches("[0-9]").alias("num"),
        name.str.count_matches("[A-Z]").alias("cap"),
        name.str.count_matches("[^a-zA-Z0-9 ]").alias("spec"),
        name.str.contains("(?i)kindle").alias("kindle"),
        name.str.contains("(?i)amazon").alias("anonymous"),
        name.str.contains("(?i)reader|book|review|author|write|liter|read|novel|romance").alias("reader"),
        name.str.contains("^[A-Z][a-z]+ [A-Z][a-z]+$").alias("real"),
        name.str.contains("(?i)mom|mother|mama|dad|father|grand").alias("parent"),
        pl.len().over("customer_name").alias("freqname"),
    ).cast(pl.Float32)
    p = p.with_columns(
        c1=C("category").list.get(1, null_on_oob=True).fill_null(""),
        c2=C("category").list.get(2, null_on_oob=True).fill_null(""),
    )
    pf = p.select(
        C("price"),
        C("c1").rank("dense").alias("cat"),
        C("c2").rank("dense").alias("subcat"),
        br.rank("dense").alias("brand"),
        pl.len().over("brand").alias("books"),
        pl.len().over("title").alias("editions"),
        pl.len().over("c2").alias("catn"),
        br.str.len_chars().alias("brandlen"),
        br.str.contains("Visit Amazon").alias("page"),
        tit.str.len_chars().alias("titlelen"),
        desc.str.len_chars().alias("desclen"),
        tit.str.count_matches(" ").alias("tokens"),
        tit.str.count_matches("[A-Z]").alias("caps"),
        tit.str.count_matches("[0-9]").alias("digits"),
        tit.str.count_matches("[^a-zA-Z0-9 ]").alias("special"),
        tit.str.count_matches(r"\(").alias("paren"),
        tit.str.extract(r"(20[0-2][0-9])", 1).cast(pl.Float32, strict=False).alias("titleyear"),
        tit.str.contains(r"(?i)christmas|holiday|halloween|advent|thanksgiving|santa|valentine").alias(
            "holiday"
        ),
        tit.str.contains(r"(?i)book [0-9]|series|novel|trilogy|saga|volume |chronicles").alias("series"),
        tit.str.contains(
            r"(?i) edition|\bed\.|\bexam|textbook|gre |sat |manual|\btest|course|introduction to|prepar|college"
        ).alias("edition"),
        tit.str.contains(r"(?i)\bguide|\bhow to|\bbeginners|step.by.step|techniques|handbook|recipe").alias(
            "guide"
        ),
        tit.str.contains(r"(?i)coloring|\bcalendar|planner|journal").alias("color"),
        tit.str.contains(r"(?i)workbook|children|kid|girl|boy|ages |school|grade").alias("child"),
        desc.str.contains(r"(?i)bestsell|best.sell|new york times").alias("best"),
        desc.str.contains(r"(?i)review|amazon|award|editorial").alias("press"),
        desc.str.contains(r"(?i)\bedition|textbook|student|academic|curriculum").alias("academic"),
        C("c1").str.contains("Romance|Literature|Mystery|Fantasy").alias("fiction"),
        C("c1")
        .str.contains("Medical|Textbook|Engineering|Business|Computers|Education|Science &|Law")
        .alias("study"),
        C("c1").str.contains("Children").alias("kids"),
        (C("price") / C("price").median().over("c2").clip(0.1, None)).alias("relprice"),
        C("price").mean().over("brand").alias("authorprice"),
        C("price").median().over("c1").alias("catprice"),
    ).cast(pl.Float32)
    log("static fields", uf.shape, pf.shape)
    tx = C("review_text").fill_null("")
    su = C("summary").fill_null("")
    L = tx.str.len_bytes().cast(pl.Float32)
    f = [
        C("rating").alias("rating"),
        C("verified").alias("verified"),
        L.alias("len"),
        L.log1p().alias("loglen"),
        su.str.len_bytes().alias("slen"),
        (su == tx).alias("same"),
        su.str.contains(r"(?i)^\s*(one|two|three|four|five) stars?\s*$").alias("stars"),
        (L < 25).alias("short"),
        (L >= 550).alias("long"),
        (tx.str.count_matches("!") / (1 + L)).alias("exclaim"),
        (tx.str.count_matches("[A-Z]") / (1 + L)).alias("capfrac"),
        (tx.str.count_matches(" ") / (1 + L)).alias("spacefrac"),
        (tx.str.count_matches("[^a-zA-Z0-9 ]") / (1 + L)).alias("special"),
        tx.str.count_matches(r"\n").alias("lines"),
        tx.str.contains(
            r"(?i)free copy|honest review|in exchange|\barc\b|received.*?copy|netgalley|advance copy"
        ).alias("arc"),
        tx.str.contains(r"(?i)kindle|e.book|ebook|amazon|library|audible|audio book").alias("device"),
        tx.str.contains(r"(?i)gift|birthday|christmas|grand|my son|my daughter|school|my child").alias(
            "gift"
        ),
        tx.str.contains(
            r"(?i)textbook|edition|class |shipping|condition|price|delivered|arrived|purchase"
        ).alias("buy"),
        tx.str.contains(
            r"(?i)series|next book|next one|can.t wait|more from|more by|author|characters"
        ).alias("series"),
        tx.str.contains(r"(?i)\bbook|read").alias("read"),
        tx.str.contains(r"(?i)recommend|review").alias("review"),
    ]
    path = db.cache / "events.parquet"
    r = db.scan("review", "review_time").select(
        C("customer_id").cast(pl.Int32).alias("u"),
        C("product_id").cast(pl.Int32).alias("p"),
        (C("review_time") - pl.lit(BASE)).dt.total_days().cast(pl.Int32).alias("d"),
        *[v.cast(pl.Float32) for v in f],
    )
    # Stream review text processing so that peak memory does not scale with raw text size.
    r.sink_parquet(path, compression="lz4")
    uf.write_parquet(db.cache / "users.parquet")
    pf.write_parquet(db.cache / "products.parquet")
    log("review preprocessing complete")


def ref(x):
    assert x.flags.c_contiguous
    return ctypes.c_void_p(x.ctypes.data)


def bcnt(g, n, w=None):
    return np.bincount(g, w, minlength=n).astype("f")


class BookGraph:
    def __init__(self, db):
        cpp = Path(__file__).with_name("books.cpp")
        lib = db.cache / "aggs.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fPIC",
                "-fopenmp",
                "-shared",
                str(cpp),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.lib = ctypes.CDLL(str(lib))
        self.static = [pl.read_parquet(db.cache / (k + ".parquet")) for k in ["products", "users"]]
        self.n = list(map(len, self.static))
        self.df = [np.ascontiguousarray(d.to_numpy(), "f") for d in self.static]
        self.price = self.df[0][:, 0].copy()
        ev = pl.read_parquet(db.cache / "events.parquet").sort(["d", "u", "p"], maintain_order=True)
        self.r = np.ascontiguousarray(ev.select("u", "p", "d").to_numpy(), np.int32)
        self.tx = np.ascontiguousarray(ev.drop(["u", "p", "d"]).to_numpy(), np.float32)
        self.R = ref(self.r)
        self.T = ref(self.tx)
        self.width = self.tx.shape[1]
        self.u, self.p, self.d = [v.copy() for v in self.r.T]
        self.ids = [self.p, self.u]
        self.ptr = []
        self.ord = []
        self.info = []
        for g, n in zip(self.ids, self.n):
            ptr = np.insert(np.bincount(g, minlength=n).cumsum(), 0, 0).astype("i")
            order = np.argsort(g, kind="stable").astype("i")
            self.ptr.append(ptr)
            self.ord.append(order)
            before = np.empty((len(g), 4), "i")
            self.lib.annotate(n, ref(ptr), ref(order), self.R, ref(before))
            self.info.append(before)
        self.order = np.lexsort((self.u, self.p)).astype("i")
        self.near = np.empty((len(ev), 4), "i")
        self.groups = [self.df[0][:, i].astype("i") for i in [3, 1, 2]]
        log("amazon loaded", self.n, len(self.d))

    def cut(self, t):
        self.t = int(t)
        self.ss = [np.empty((n, 10), "i") for n in self.n]
        for i in [0, 1]:
            self.lib.summarize(
                self.n[i],
                self.t,
                ref(self.ptr[i]),
                ref(self.ord[i]),
                self.R,
                self.T,
                self.width,
                ref(self.price),
                ref(self.ss[i]),
            )
        self.lib.nearest(self.n[0], self.t, ref(self.ptr[0]), ref(self.order), self.R, ref(self.near))

    def roll(self, offset):
        import peers

        for i in (0, 1):
            prior = self.ss[i][:, 1]
            active = prior > 0
            if offset:
                s, e = np.searchsorted(self.d, [self.t, self.t + 91], side="right")
                g = self.ids[i][s:e]
                y = bcnt(g, self.n[i])
                amount = bcnt(g, self.n[i], self.price[self.p[s:e]])
                ids = np.flatnonzero(active | (y > 0)) if not i else np.flatnonzero(active)
            else:
                ids = np.arange(self.n[0]) if not i else np.flatnonzero(active)
            ids = ids.astype("i")
            x, names = self.features(i, ids)
            if i == 0:
                us = np.flatnonzero(self.ss[1][:, 1] > 0).astype("i")
                user_extra, item_extra = peers.features(self, self.t, us, ids)
            extra = user_extra if i else item_extra
            x = np.column_stack([x, extra.to_numpy()])
            names += list(extra.columns)
            label = dict(id=ids, active=active[ids])
            if offset:
                label.update(num=y[ids], amt=amount[ids])
            yield ("item" if not i else "user"), x, names, label

    def features(self, i, ids):
        t = self.t
        p = self.df[0]
        u = self.df[1]
        args = (
            i,
            t,
            len(ids),
            ref(ids),
            ref(self.ptr[i]),
            ref(self.ord[i]),
            self.R,
            self.T,
            self.width,
            ref(p),
            p.shape[1],
            ref(u),
            u.shape[1],
            ref(self.ss[i]),
            ref(self.ss[1 - i]),
            ref(self.info[1 - i]),
            ref(self.near),
        )
        buf = ctypes.create_string_buffer(60000)
        nf = self.lib.make(*args[:2], 1, *args[3:], None, 0, buf)
        names = buf.value.decode().split()
        assert len(names) == nf
        x = np.empty((len(ids), nf), dtype="f")
        assert self.lib.make(*args, ref(x), nf, None) == nf
        # Calendar and author/category trends
        date = BASE + TD(days=int(t))
        q = date.dayofyear

        def f(k):
            return x[:, names.index(k)]

        extra = {
            "key": ids,
            "year": t / 365,
            "month": date.month,
            "jan": (q < 50 or q >= 330),
            "hol": 235 <= q <= 305,
            "m": np.cos(2 * np.pi * q / 365.0),
            "m1": np.sin(2 * np.pi * q / 365.0),
        }
        if i == 0:
            for k, grp in zip(("author", "cat", "subcat"), self.groups):
                g = grp[ids]
                ng = grp.max() + 1

                def gr(a):
                    return bcnt(grp, ng, a)[g]

                s = self.ss[0]
                alln = gr(s[:, 0])
                rn = gr(s[:, 1])
                yr = gr(s[:, 2])
                au = gr(s[:, 0] > 0)
                ru = gr(s[:, 1] > 0)
                extra.update(
                    {
                        k + "cnt": au,
                        k + "active": ru,
                        k + "q": rn,
                        k + "y": yr,
                        k + "all": alln,
                        k + "new": gr((s[:, 0] > 0) & (s[:, 3] < 91)),
                        k + "trend": (rn + 1) / (yr + 4),
                        k + "share": (f("n91") + 1) / (rn + 1),
                        k + "ever": (f("count") + 1) / (alln + 1),
                        k + "activity": ru / (au + 0.1),
                        k + "avg": rn / (ru + 0.1),
                        k + "prior": (yr + 5) / (alln + 10),
                        k + "other": rn - f("n91"),
                    }
                )
            extra.update(
                pubyear=p[ids, 16] - date.year,
                quarterGrowth=(f("n91") + 0.5) / (f("q1") + 0.5),
                seasonal=(f("q3") + 0.5) / (f("q2") + 0.5),
                forecast=0.48 * f("n91") + 0.24 * (f("n182") - f("n91")) + 0.28 * f("q3"),
                wavg=(f("dec40") * 2.35 + f("dec90") + f("n91")) / 3,
            )
        else:
            extra.update(
                amount=f("amt91") / (f("spent") + 1),
                minrel=f("min24") / (f("avgPrice") + 0.1),
                favg=f("spent") / (f("days") + 0.1),
                pmaxrate=f("max24") / (f("spent") + 0.01),
                px=f("medPrice") * f("n91"),
                bookgap=ids - f("lowId"),
                closeRate=f("other34") / (f("count") + 0.5),
            )
        zz = np.column_stack([np.broadcast_to(k, len(ids)) for k in extra.values()]).astype("f")
        names = names + list(self.static[i].columns) + list(extra)
        X = np.concatenate([x, self.df[i][ids], zz], 1)
        return X, names


def gen(db):
    dest = db.cache / "features_peer.json"
    if DEV and dest.exists():
        return json.loads(dest.read_text())
    if not (DEV and (db.cache / "products.parquet").exists()):
        prepare(db)
    g = BookGraph(db)
    dates = [i * 91 for i in range(14, -1, -1)]
    # The market expanded rapidly in the early years of the sample. Learn
    # both raw and de-trended quantities. For the latter, the observed
    # volume change is part of the *training target*, not a feature.
    end = when(db.cut)

    def volume(k):
        return (len(g.d) - np.searchsorted(g.d, end - k, side="right")) / k

    momentum = (0.65 * volume(14) + 0.35 * volume(28)) / volume(91)
    meta = {"dates": dates, "market": {}, "scale": float(np.clip(0.926 * momentum**0.6, 0.84, 1.02))}
    for off in dates:
        t = when(db.cut) - off
        g.cut(t)
        for k, x, names, label in g.roll(off):
            np.save(db.cache / f"{k}{off}.npy", np.asfortranarray(x))
            np.savez(db.cache / f"{k}{off}.npz", **label)
            log(k, off, x.shape)
            meta[k] = names
            if k == "item" and off:
                base = x[:, names.index("n91")]
                future = label["num"]
                mature = (x[:, names.index("age")] > 365) & (x[:, names.index("n365")] >= 50)
                r = future.sum() / base.sum()
                back = future[mature].sum() / base[mature].sum() / 0.85
                meta["market"][str(off)] = [float(np.log(r)), float(np.log(back))]
            del x
    dest.write_text(json.dumps(meta))
    return meta


def train_data(db, meta, task):
    side = task.split("-")[0]
    names = meta[side]
    arr = []
    sel = []
    nums = []
    amts = []
    days = []
    for off in meta["dates"]:
        cache = db.cache / f"{side}{off}"
        x = np.load(str(cache) + ".npy", mmap_mode="r")
        lab = np.load(str(cache) + ".npz")
        if off == 0:
            z = np.asarray(x)
            ids = lab["id"]
            break
        a = lab["active"] if task != "item-ltv" else (lab["num"] > 0)
        sel.append(a)
        arr.append(x)
        nums.append(lab["num"][a])
        amts.append(lab["amt"][a])
        days.append(np.full(a.sum(), off, "f"))
    y = np.concatenate(nums)
    v = np.concatenate(amts)
    days = np.concatenate(days)
    x = np.empty((len(y), len(names)), dtype="f", order="F")
    offset = 0
    for a, b in zip(arr, sel):
        nn = b.sum()
        x[offset : offset + nn] = a if nn == len(a) else a.T[:, b].T
        offset += nn
    log(task, x.shape, z.shape)
    return x, y, v, z, names, days, ids


def align(db, task, ids):
    key = "customer_id" if task.startswith("user") else "product_id"
    q = db.query(task)[key]
    ii = pd.Index(ids).get_indexer(q)
    return ii


def churn(db, task, x, y, z, names, day, ids):
    ii = align(db, task, ids)
    tv = db.y(task)
    y = (y == 0).astype("f")

    def evaluate(p, k):
        score(task, tv, p[ii], k)

    base = np.exp(-day / 710)
    base /= base.mean()
    sea = np.where(day % 364 == 0, 2.1, 1) * base**0.75
    sea /= sea.mean()
    pm = []
    for i, (n, d, lr, w) in enumerate([(770, 7, 0.082, base), (930, 6, 0.078, None), (620, 8, 0.089, sea)]):
        p = cat(
            x,
            y,
            z,
            n=n,
            d=d,
            lr=lr,
            w=w,
            seed=30 + i,
            gpu=True,
            imp=names if i == 0 else False,
            border_count=96,
            l2=4,
        )
        evaluate(p, "cat" + str(i))
        pm.append(p)
    prob = np.mean(pm, 0)
    evaluate(prob, "cats")
    if DEV:
        np.save(db.cache / (task + "_cat.npy"), prob)
    return prob


def calc_item(db, meta):
    task = "item-churn"
    x, y, v, z, names, day, ids = train_data(db, meta, task)
    prob = churn(db, task, x, y, z, names, day, ids)
    del x, y, z
    gc.collect()
    from books_net import item_net

    prob, raw, adjusted = item_net(db, meta, prob)
    db.emit(task, prob[align(db, task, ids)])
    gc.collect()
    task = "item-ltv"
    x, y, v, z, names, day, ids = train_data(db, meta, task)
    ii = align(db, task, ids)

    def get(x, k):
        return x[:, names.index(k)]

    price = get(z, "price")
    px = get(x, "price")

    def out(v):
        return (np.maximum(v, 0) * price)[ii]

    # Model the label table's quantity distribution, convert back to dollars
    # with the catalogue price. Lagged annual, short and long-run trends.
    def proxy(a):
        return np.log(
            0.8 + 0.41 * get(a, "wavg") + 0.32 * get(a, "n91") + 0.14 * get(a, "q3") + 0.13 * get(a, "q1")
        )

    ly = np.log(y)
    bx = proxy(x)
    bz = proxy(z)
    base = np.exp(-day / 800)
    base /= base.mean()
    # Variation in aggregate demand tends to affect popular titles more
    # than the lower tail (quantity is at least one, given the task).
    scale = (1 + np.exp(bx * 0.24)) * (px.clip(6, 160) / 16) ** 0.37
    scale /= scale.mean()
    fac = np.exp(bx) / (np.exp(bx) + 1.2)
    trends = np.array([meta["market"].get(str(j * 91), [0, 0]) for j in range(len(meta["dates"]))], dtype="f")
    rate, sales = trends[(day / 91).astype(int)].T

    def model(k, d, n, lr, w, trend):
        p = cat(
            x,
            ly - bx - fac * trend,
            z,
            False,
            n=n,
            d=d,
            lr=lr,
            w=w,
            seed=12 + k,
            gpu=True,
            loss="RMSE",
            l2=4,
            border_count=96,
            imp=names if k == 0 else False,
        )
        return np.exp(p + bz)

    tree = np.mean(
        [
            model(0, 7, 625, 0.082, base * scale, rate),
            model(1, 6, 740, 0.078, base, rate),
            model(2, 6, 740, 0.078, base * scale, sales),
        ],
        0,
    )
    climate = meta["scale"] ** (np.exp(bz) / (np.exp(bz) + 1.2))
    answer = np.round(0.18 * raw + (0.23 * tree + 0.59 * adjusted) * climate).clip(min=1)
    db.emit(task, out(answer))


def calc_user(db, meta):
    x, y, v, z, names, day, ids = train_data(db, meta, "user-churn")
    prob = churn(db, "user-churn", x, y, z, names, day, ids)
    from books_net import user_net

    prob, q = user_net(db, x, y, v, z, names, day, ids, prob)
    db.emit("user-churn", prob[align(db, "user-churn", ids)])
    db.emit("user-ltv", q[align(db, "user-ltv", ids)])


def main():
    db = Data("amazon")
    meta = gen(db)
    gc.collect()
    calc_item(db, meta)
    gc.collect()
    calc_user(db, meta)
    if not DEV:
        for f in db.cache.glob("*"):
            f.unlink()


if __name__ == "__main__":
    main()
