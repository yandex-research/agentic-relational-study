"""Catalogue text neighbours and region/context features for ad CTR."""

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

C = pl.col
DAY = 86400


def ad_extra(ads, ctr, s, t):
    c = ctr.filter(C("ts") <= t)
    ss = s.filter(C("ts") <= t)
    for i, cols in enumerate([["cate"], ["loc"], ["cate", "loc"], ["cate", "qid"], ["ip"], ["u"]]):
        names = ["n", "ctr", "ops", "qrate", "adv", "dus"]
        f = ss.group_by(cols).agg(
            pl.len().alias("n"),
            ((C("click").sum() + 0.3) / (C("imp").sum() + 50)).alias("ctr"),
            C("imp").mean().alias("ops"),
            C("query").mean().alias("qrate"),
            C("u").n_unique().alias("dus"),
            (C("ts") > t - 3 * DAY).sum().truediv(pl.len() + 1).alias("adv"),
        )
        c = c.join(f.rename({k: f"{k}{i}" for k in names}), on=cols, how="left", maintain_order="left")
    feats = [
        fn(f"{k}{j}").alias(f"multi_{k}{j}_{i}")
        for i, fn in enumerate([pl.mean, pl.median, pl.last])
        for j in range(6)
        for k in names
    ]
    feats += [
        C("hc").quantile(0.75).alias("p75"),
        C("hc").quantile(0.25).alias("p25"),
        C("hc").value_counts().struct.field("count").max().alias("mode_n"),
        C("hc").last().alias("lhc2"),
        C("hc").head(3).mean().alias("firsthc"),
        C("hc").tail(8).mean().alias("endhc"),
        C("hc").tail(4).mean().alias("endhc2"),
        C("hc").filter(C("query") == 1).mean().alias("queryhc"),
        C("top").tail(5).mean().alias("endtop"),
        C("hc").filter(C("hc") > 0).mean().alias("meanpos"),
        (C("hc") < 0.0005).mean().alias("hc_frac"),
        C("hc").n_unique().truediv(pl.len()).alias("hc_var"),
        (C("top").diff().abs()).mean().alias("stdtop"),
        (C("ts").diff() / 3600).median().alias("intermed"),
        (C("ts").diff() / 3600).mean().alias("intermean"),
        (C("ts").diff() / 3600).max().alias("intermax"),
        (C("ts").diff() / 3600).last().alias("interlast"),
        C("loc").n_unique().truediv(C("u").n_unique()).alias("locuser"),
        C("qid").n_unique().truediv(pl.len()).alias("queryfrac"),
    ]
    out = c.group_by("ad").agg(feats).to_pandas().set_index("ad")
    out["modenfrac"] = out.mode_n / out.intermean
    return out.astype("f")


def sim(ads):
    x = ads.to_pandas()
    v = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), min_df=2, sublinear_tf=True, dtype=np.float32
    ).fit_transform(x.Title)
    # Top neighbours on the context-ad catalogue, independent of queries
    ix = []
    score = []
    for start in range(0, len(x), 800):
        s = (v[start : start + 800] @ v.T).toarray()
        s *= np.where(x.cat.values[start : start + len(s), None] == x.cat.values[None, :], 1, 0.68)
        s[np.arange(len(s)), np.arange(start, start + len(s))] = -1
        a = np.argpartition(-s, kth=12, axis=1)[:, :12]
        ix.append(a)
        score.append(np.take_along_axis(s, a, axis=1))
    return np.vstack(ix), np.vstack(score)


def augment(base, sim):
    ix, score = sim
    f = {}
    f["sim"] = score.mean(1)
    f["smax"] = score.max(1)
    for k in [
        "n0",
        "rate0",
        "people0",
        "days0",
        "ctr0",
        "start0",
        "hc0",
        "hc4",
        "sm0",
        "top0",
        "intense",
        "daily1",
        "daily2",
        "daily4",
        "daily7",
        "growth4",
        "geo0",
        "avg",
        "pdaily0",
        "pause",
        "Price",
        "prior0",
        "nhc0",
    ]:
        g = base[k].values[ix]
        w = score * np.isfinite(g)
        f["sim" + k] = (w * np.nan_to_num(g)).sum(1) / w.sum(1).clip(0.01)
        if k in ["n0", "daily4", "top0", "ctr0", "hc0", "avg", "prior0", "days0"]:
            f["simax" + k] = np.nan_to_num(g).max(1)
            f["lgsim" + k] = (w * np.log1p(np.nan_to_num(g))).sum(1) / w.sum(1).clip(0.01)
    out = base.join(pd.DataFrame(f, index=base.index))
    out["nratio"] = out.daily4 / (out.simdaily4 + 0.25)
    out["hcratio"] = out.hc0 / (out.simhc0 + 0.0001)
    out["e0"] = out.n0.fillna(0) / (out.history + 1)
    out["e2"] = out.decay30 / 3
    out["e4"] = out.decay70 / 7
    out["dy"] = np.exp(0.80 * np.log(out.daily4.fillna(0) + 1) + 0.20 * out.lgsimdaily4)
    out["evol"] = (out.urate0 + out.pdaily4.fillna(0) + out.pdaily2.fillna(0)) / 3
    return out.replace([np.inf, -np.inf], np.nan).astype("f")
