"""Metadata and similar-item statistics for the cold-start tail."""

import numpy as np
import pandas as pd
import polars as pl
from groups import keys


def book_text(d):
    p = d.db("product").sort("product_id")
    b = pl.col("brand").fill_null("")
    t = pl.col("title").fill_null("")
    s = pl.col("description").fill_null("")
    pat = {
        "best": r"best.?sell|best.?selling",
        "best1": "#1|number one|no. 1|# 1",
        "nyt": r"york times|usa today|wall street journal",
        "praise": "praise|review|publisher|library journal|booklist|weekly|kirkus|amazon.com",
        "award": r"award|pulitzer|medal|prize",
        "edition": "edition|reprint|revised|study guide|course|textbook|academic",
        "sales": r"million|translated|languages|copies",
        "web": r"www|http|facebook|twitter|\.com",
        "novelist": r"novel|author of|sequel|fiction",
        "kid": r"children|kids|school",
        "thrill": r"thriller|mystery|suspense|crime",
        "rom": r"romance|romantic|steamy|sexy",
        "js": "javascript|function|display:|format|<div|<span",
        "star": r"starred|\bstars\b|\*\*\*",
        "digits": "[0-9]",
        "newyork": "new york|london",
        "gift": "christmas|holiday|valentine|santa|halloween|new year",
        "univ": "university|professor|ph\\.?d\\.?",
        "paper": r"paperback|hardcover|large print|audio|cd\b|dvd\b|by [a-z]+ [a-z]+ \(",
        "classic": "classic|penguin|vintage|edition|illustrated|adapted",
        "plu": "other books|also wrote|written|over [0-9]|international|worldwide",
    }
    X = (
        p.select(
            [s.str.contains("(?i)" + w).alias("d_" + k) for k, w in pat.items()]
            + [t.str.contains("(?i)" + w).alias("t_" + k) for k, w in pat.items()]
            + [
                s.str.count_matches(" ").alias("space"),
                s.str.count_matches("<").alias("html"),
                s.str.count_matches("&").alias("esc"),
                s.str.count_matches("[0-9]").alias("digs"),
                s.str.count_matches('"').alias("quot"),
                s.str.count_matches(r"\b[A-Z][A-Z]+\b").alias("caps"),
                s.str.count_matches("<i>|<em>").alias("italics"),
                s.str.count_matches("<br").alias("para"),
                s.str.extract_all("(?:19|20)[0-9]{2}")
                .list.max()
                .cast(pl.Float32)
                .alias("recentyear"),
                s.str.extract_all("(?:19|20)[0-9]{2}")
                .list.min()
                .cast(pl.Float32)
                .alias("earlyyear"),
                s.str.contains("^<").alias("leadtag"),
                s.str.contains('^"').alias("leadquote"),
                b.str.count_matches(" ").alias("bspace"),
                t.str.count_matches(" ").alias("tspace"),
                t.str.contains("(?i)book|vol|part|series").alias("part"),
                t.str.contains("(?i)novel").alias("novel"),
                t.str.contains("(?i)volume 1|book 1").alias("book1"),
                t.str.contains("(?i)book|novel|thriller|paperback|large print").alias("nov"),
                t.str.contains("(?i)^the ").alias("the"),
                t.str.contains("(?i)(:|\\(|-|by |\\[)").alias("decor"),
                t.str.contains("^[A-Z]").alias("upper"),
                t.str.contains("(?i)^by |^books|^[(]").alias("by"),
                t.str.count_matches("[A-Z]").alias("tuc"),
                t.str.count_matches("[0-9]").alias("tnum"),
                (pl.col("price") >= 29).alias("costly"),
            ]
        )
        .to_pandas()
        .astype("float32")
    )
    X["price_log"] = np.log1p(p["price"].to_numpy())
    X["pirate"] = np.isin(p["price"].to_numpy(), [597.65, 574.53, 999.98, 999.99, 999.00]).astype(
        "int8"
    )
    name = (
        t.str.to_lowercase()
        .str.replace_all("^(the |a )", "")
        .str.split("(")
        .list.first()
        .str.split(":")
        .list.first()
        .str.replace_all("[^a-z0-9]", "")
        .str.slice(0, 35)
    )
    title = keys(p.select(name.alias("name"))["name"].to_numpy())
    X["titcount"] = np.bincount(title)[title]
    desc = keys(p.select(s.str.slice(0, 100).alias("name"))["name"].to_numpy())
    X["desccount"] = np.bincount(desc)[desc]
    return X.astype("float32"), title, desc


def extend(x, book):
    X, title, desc = book
    ids = x.index.to_numpy(dtype=np.int64)
    D = {}
    for key, gr in [
        ("author", x.brand.to_numpy()),
        ("title", title[ids]),
        ("desc", desc[ids]),
        ("zone", ids // 75),
        ("region", ids // 500),
    ]:
        index = keys(gr)
        n = pd.Series(x.n.fillna(0).to_numpy())
        n91 = pd.Series(x.n91.fillna(0).to_numpy())
        D[key + "num"] = np.bincount(index)[index]
        D[key + "books"] = np.bincount(index, weights=n > 0)[index]
        D[key + "unread"] = np.bincount(index, weights=n == 0)[index]
        D[key + "rev"] = np.bincount(index, weights=n)[index]
        D[key + "recent"] = np.bincount(index, weights=n91)[index]
        D[key + "avg"] = D[key + "rev"] / (D[key + "books"] + 0.1)
        D[key + "share"] = D[key + "recent"] / (D[key + "rev"] + 0.1)
        D[key + "top"] = n.groupby(index).transform("max").to_numpy()
        D[key + "toprec"] = n91.groupby(index).transform("max").to_numpy()
        D[key + "avgpr"] = np.bincount(index, weights=x.price.values)[index] / D[key + "num"]
        D[key + "rel"] = x.price.values / (D[key + "avgpr"] + 0.01)
    return pd.concat([x, X.loc[ids], pd.DataFrame(D, index=ids, dtype="float32")], axis=1)
