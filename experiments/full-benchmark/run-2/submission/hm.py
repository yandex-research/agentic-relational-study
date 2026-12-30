"""Weekly fashion-segment forecasting."""

import numpy as np
import polars as pl
from retail import build, c


def data(d):
    p = d.db("article").sort("article_id")
    u = d.db("customer").sort("customer_id")
    u = u.with_columns(
        c("postal_code").rank("dense").cast(pl.Int32).alias("zip"),
        pl.len().over("postal_code").alias("town"),
        (c("club_member_status") == "ACTIVE").alias("club"),
        (c("club_member_status") == "PRE-CREATE").alias("new"),
        (c("fashion_news_frequency") == "Regularly").alias("mail"),
    )
    users = u.select(
        "age",
        "Active",
        "club",
        "FN",
        "mail",
        "new",
        "town",
        c("age").mean().over("zip").alias("localage"),
        c("club").mean().over("zip").alias("clubfrac"),
        c("mail").mean().over("zip").alias("mailfrac"),
        c("age").is_null().alias("unk_age"),
        c("club_member_status").is_null().alias("unk_club"),
        c("fashion_news_frequency").is_null().alias("unk_mail"),
    )
    p = p.with_columns(
        c("index_code").rank("dense").alias("ix"),
        c("product_group_name").rank("dense").alias("group"),
        pl.len().over("product_code").alias("variants"),
        (c("article_id") - c("article_id").min().over("product_code")).alias("variant"),
    )
    products = p.select(
        "product_code",
        "department_no",
        "index_group_no",
        "product_type_no",
        "section_no",
        "ix",
        "group",
        "graphical_appearance_no",
        "colour_group_code",
        "perceived_colour_value_id",
        "perceived_colour_master_id",
        "garment_group_no",
        "variants",
        "variant",
        c("detail_desc").str.len_chars().alias("desc"),
        c("prod_name").str.len_chars().alias("namelen"),
        pl.len().over("prod_name").alias("same_name"),
        pl.len().over("detail_desc").alias("same_desc"),
        c("prod_name").str.contains("(?i)pack").alias("pack"),
        c("detail_desc").str.contains("(?i)wool|knit").alias("warm"),
        c("detail_desc").str.contains("(?i)cotton").alias("cotton"),
        c("detail_desc").str.contains("(?i)short").alias("short"),
    )
    raw = d.db("transactions")
    money = (c("price") * 59000).round(0)
    x = raw.select(
        c("customer_id").alias("uid"),
        c("article_id").alias("pid"),
        c("t_dat").dt.epoch("d").alias("day"),
        (money / 59).alias("amt"),
        (c("sales_channel_id") - 1).alias("web"),
        ((money % 100) == 99).alias("regular"),
        (money % 100).alias("cent"),
        ((money % 10) != 9).alias("coupon"),
    )
    # Floating amount and price consistency can distinguish a product-wide
    # promotion from a customer using their loyalty coupon.
    a = x["uid"].to_numpy()
    b = x["pid"].to_numpy()
    v = np.empty((len(x), 6), np.float32)
    for i, (z, idx) in enumerate(
        [
            (u["age"].fill_null(35), a),
            (u["mail"].fill_null(False), a),
            (p["section_no"], b),
            (p["index_group_no"], b),
            (p["variants"], b),
        ]
    ):
        v[:, i] = z.to_numpy()[idx]
    # Basket size, available at transaction day end
    v[:, 5] = x.select(pl.len().over("uid", "day"))[:, 0].to_numpy()
    x = x.with_columns(
        pl.Series(k, v[:, i])
        for i, k in enumerate(["age", "mail", "section", "index", "variants", "basket"])
    )
    # 13 columns total (two keys + day + 10 covariates)
    x = x.drop("mail")
    ku = [u["zip"].to_numpy()]
    kp = [
        p[k].to_numpy()
        for k in [
            "product_code",
            "product_type_no",
            "department_no",
            "section_no",
            "colour_group_code",
        ]
    ]
    return users, products, x, ku, kp


def run(d):
    paths = build(d, *data(d))
    from shop_models import train_hm

    train_hm(d, paths)
