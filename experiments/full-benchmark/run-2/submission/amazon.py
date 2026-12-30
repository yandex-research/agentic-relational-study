"""Book review frequency, customer value, and demand."""

import polars as pl
from retail import build, c


def data(d):
    p = d.db("product").sort("product_id")
    u = d.db("customer").sort("customer_id")
    ct = c("category")
    brand = c("brand")
    name = c("customer_name")
    title = c("title")
    u = u.with_columns(
        (name == "Amazon Customer").alias("anon"),
        pl.len().over("customer_name").alias("namesakes"),
        name.str.len_chars().alias("namelen"),
    )
    users = u.select(
        "anon",
        "namelen",
        "namesakes",
        "customer_id",
        name.str.count_matches(" ").alias("nspace"),
        name.str.count_matches("[0-9]").alias("num"),
        name.str.count_matches("[A-Z]").alias("upper"),
        name.str.contains("(?i)reader|book|kindle|author|writer").alias("pro"),
        name.str.contains("(?i)customer|amazon").alias("cust"),
        name.str.contains("(?i)mom|mother|teacher").alias("mom"),
    )
    p = p.with_columns(
        *[
            ct.list.get(i, null_on_oob=True)
            .str.replace_all("&amp;", "&")
            .fill_null("unknown")
            .alias("name" + str(i))
            for i in [1, 2]
        ],
        brand.str.replace_all("Visit Amazon's ", "")
        .str.replace(" Page$", "")
        .str.to_lowercase()
        .alias("author"),
    )
    p = p.with_columns(
        [
            c(key).rank("dense").alias(label)
            for key, label in [("author", "au"), ("name1", "cat"), ("name2", "cat2")]
        ]
    )
    p = p.with_columns(pl.len().over("author").alias("authorbooks"))
    products = p.select(
        "au",
        "cat",
        "cat2",
        "authorbooks",
        "product_id",
        "price",
        pl.len().over("name1").alias("typebooks"),
        pl.len().over("name2").alias("type2books"),
        pl.len().over("title").alias("titlebooks"),
        pl.len().over("price").alias("sameprice"),
        c("price").median().over("name1").alias("typeprice"),
        c("price").median().over("author").alias("authorprice"),
        ct.list.len().alias("depth"),
        ct.list.get(1, null_on_oob=True).str.contains("&amp;").alias("amp"),
        title.str.len_chars().alias("len"),
        brand.str.len_chars().alias("blen"),
        brand.str.starts_with("Visit Amazon").alias("brandpage"),
        c("description").str.len_chars().alias("desc"),
        title.str.count_matches(r"\d").alias("digits"),
        title.str.contains("(?i)book|series|novel|vol").alias("series"),
        title.str.contains("(?i)edition|textbook|college|student|guide").alias("school"),
        title.str.contains("(?i)christmas|holiday|santa|thanksgiving|halloween").alias("holiday"),
        title.str.contains(r"\(").alias("par"),
        title.str.extract(r"(20[0-2]\d)", 1).cast(pl.Float32).alias("year"),
        (c("product_id") // 1000).alias("cohort"),
    )
    ku = [(u["customer_id"] // 128).to_numpy(), (u["customer_id"] // 1024).to_numpy()]
    kp = [p[k].fill_null(0).to_numpy() for k in ["au", "cat", "cat2"]] + [
        (p["product_id"] // 100).to_numpy()
    ]
    # Style features of individual reviews (process in bounded chunks).
    import pyarrow.parquet as pq

    parts = []
    for batch in pq.ParquetFile(d.root / "db/review.parquet").iter_batches(300000):
        txt = c("review_text")
        sm = c("summary")
        r = pl.from_arrow(batch).filter(c("review_time") <= d.cut)
        q = r.select(
            c("customer_id").alias("uid"),
            c("product_id").alias("pid"),
            c("review_time").dt.epoch("d").alias("day"),
            c("verified").cast(pl.Float32),
            "rating",
            txt.str.len_bytes().alias("nchar"),
            sm.str.len_bytes().alias("nsm"),
            txt.str.count_matches("!").clip(0, 20).alias("excited"),
            sm.str.contains("^(One Star|Two Stars|Three Stars|Four Stars|Five Stars)$").alias(
                "default"
            ),
            txt.str.contains(
                "(?i)free copy|honest review|in exchange|netgalley|advance reader"
            ).alias("promo"),
            txt.str.contains(
                "(?i)next book|series|sequel|next one|next in|next installment|author"
            ).alias("loyal"),
            txt.str.contains("(?i)gift|grand|daughter|son |class|school|kid|child").alias("family"),
        )
        parts.append(q)
    q = pl.concat(parts)
    data = q.select(
        "uid",
        "pid",
        "day",
        pl.Series("price", p["price"].to_numpy()[q["pid"].to_numpy()]),
        *q.columns[3:],
    )
    return users, products, data, ku, kp


def run(d):
    paths = build(d, *data(d))
    from shop_models import train_az

    train_az(d, paths)
