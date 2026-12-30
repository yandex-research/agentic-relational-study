"""Genre mix and historical audience statistics for Amazon users."""

import numpy as np
import polars as pl
from retail import day

c = pl.col


class Audience:
    def __init__(self, d):
        p = (
            d.scan("product")
            .select("product_id", "category", "brand", "title", "price")
            .collect()
            .sort("product_id")
        )
        g = (
            c("category")
            .list.get(1, null_on_oob=True)
            .str.replace_all("&amp;", "&")
            .fill_null("unknown")
        )
        self.genres = (
            p.select(
                *[
                    (g == k).alias("c" + str(i))
                    for i, k in enumerate(
                        [
                            "Literature & Fiction",
                            "Mystery, Thriller & Suspense",
                            "Children's Books",
                            "Romance",
                            "Science Fiction & Fantasy",
                            "Teen & Young Adult",
                            "Christian Books & Bibles",
                            "History",
                            "Crafts, Hobbies & Home",
                            "Cookbooks, Food & Wine",
                            "Self-Help",
                            "Business & Money",
                            "unknown",
                        ]
                    )
                ],
                c("title").str.contains("(?i)book|vol|novel|series").alias("series"),
                c("title")
                .str.contains("(?i)christmas|santa|thanksgiving|halloween")
                .alias("holiday"),
                c("title")
                .str.contains("(?i)edition|textbook|college|student|guide")
                .alias("school"),
                c("brand").str.starts_with("Visit Amazon").alias("author"),
            )
            .fill_null(False)
            .to_numpy(order="fortran")
        )
        self.brand = p.select(c("brand").rank("dense").fill_null(0))[:, 0].to_numpy().astype("i")
        self.np = len(p)
        self.nu = d.scan("customer").select(pl.len()).collect().item()
        ev = (
            d.scan("review")
            .select(
                "customer_id",
                "product_id",
                c("review_time").dt.epoch("d").cast(pl.Int32).alias("day"),
            )
            .collect()
            .sort("day")
        )
        self.u = ev["customer_id"].to_numpy().astype("i")
        self.v = ev["product_id"].to_numpy().astype("i")
        self.t = ev["day"].to_numpy()
        # For each review day compute intervals between distinct reviewing
        # dates. The forward gaps are *only* accumulated for examples with
        # their full outcome window in the history of the current snapshot.
        keys = self.u.astype("int64") * 100000 + self.t
        daily, ix, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        nxt = np.diff(daily, append=int(1e14))
        prev = np.diff(daily, prepend=int(-1e14))
        self.res = np.stack(
            [(nxt[ix] <= 91), (nxt[ix] <= 14), (prev[ix] <= 91), (prev[ix] <= 14), (cnt[ix] > 1)],
            axis=0,
        ).astype(np.int8)

    def at(self, t, ids):
        tm = day(t)
        start = self.t.searchsorted(tm - 91, side="right")
        stop = self.t.searchsorted(tm, side="right")
        uid = self.u[start:stop]
        pid = self.v[start:stop]
        # Historical aggregates are defined for all customers and use no
        # labels or query-side context from the forecast period.
        size = np.maximum(1, np.bincount(uid, minlength=self.nu)[ids])
        out = []

        def add(a):
            out.append((np.bincount(uid, weights=a, minlength=self.nu)[ids] / size).astype("f"))

        for g in self.genres.T:
            add(g[pid])
        for ix in [0, 1]:
            b = self.v[:start]
            b = b if ix == 0 else self.brand[b]
            group = pid if ix == 0 else self.brand[pid]
            ng = int(self.np + 1)
            n = np.bincount(b, minlength=ng)
            add(np.log1p(n[group]))
            for feat in self.res:
                val = np.bincount(b, weights=feat[:start], minlength=ng)
                prior = (val + 2) / (n + 4)
                add(prior[group])
        # Reader base of the books currently under review. Work with the
        # current 91-day period, and each peer's history prior to this period.
        prev = np.bincount(self.u[:start], minlength=self.nu)[uid]
        rec = np.bincount(
            self.u[self.t.searchsorted(tm - 182, "right") : start], minlength=self.nu
        )[uid]
        span = np.bincount(
            self.u[self.t.searchsorted(tm - 365, "right") : start], minlength=self.nu
        )[uid]
        for v in [
            prev == 0,
            prev >= 10,
            np.log1p(prev),
            rec > 0,
            np.log1p(span),
            self.res[4, start:stop],
            self.res[2, start:stop],
        ]:
            numer = np.bincount(pid, weights=v, minlength=self.np)
            denom = np.bincount(pid, minlength=self.np)
            add((numer[pid] - v) / (denom[pid] + 1))
        return np.column_stack(out)
