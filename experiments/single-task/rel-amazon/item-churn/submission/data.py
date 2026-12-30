"""Load the static catalogue and the time-stamped review log."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '12')
import datetime as dt
import time
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path('/input/relbench/rel-amazon')
TASK = ROOT/'tasks/item-churn'
DB = ROOT/'db'
WORK = Path(os.environ.get('CHURN_CACHE', '/work/cache'))
WORK.mkdir(exist_ok=True, parents=True)
START = dt.date(2008, 1, 1)
VAL = dt.date(2015, 10, 1)
TEST = dt.date(2016, 1, 1)


def to_day(date):
    if isinstance(date, str):
        date = dt.date.fromisoformat(date)
    return (date - START).days


def to_date(day):
    return START + dt.timedelta(days=int(day))


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def task_table(name):
    return pl.read_parquet(TASK/(name + '.parquet')).select(pl.col('product_id').cast(pl.Int32).alias('p'), (pl.col('timestamp').cast(pl.Date) - START).dt.total_days().cast(pl.Int32).alias('t'), pl.col('churn').cast(pl.Float32).alias('y'))


def load_raw(end):
    return pl.scan_parquet(DB/'review.parquet').filter(pl.col('review_time') <= to_date(end))


def review_columns():
    return [pl.col('product_id').cast(pl.Int32).alias('p'),
        pl.col('customer_id').cast(pl.Int32).alias('u'),
        (pl.col('review_time').cast(pl.Date) - START).dt.total_days().cast(pl.Int32).alias('d'),
        pl.col('rating').cast(pl.Float32).alias('r'), pl.col('verified').cast(pl.Float32).alias('v')]


def load_products():
    return pl.read_parquet(DB/'product.parquet').sort('product_id')


def product_groups(prod):
    brand = pl.col('brand').fill_null('')
    category = pl.col('category').list.eval(pl.element().str.replace_all('&amp;', '&', literal=True))
    title = pl.col('title').fill_null('')
    clean_title = title.str.to_lowercase().str.replace(r'\s*[:\(\[].*$', '').str.replace_all(r'[^a-z0-9]+', '')
    def cat_id(x):
        return x.rank('dense').fill_null(0).cast(pl.Int32)
    return prod.select(cat_id(brand.str.to_lowercase().str.replace("^visit amazon's ",
        '').str.replace(' page$', '').str.replace_all(r'[^a-z0-9]', '')).alias('author'),
                cat_id(category.list.get(1, null_on_oob=True)).alias('cat'),
                cat_id(category.list.get(2, null_on_oob=True)).alias('subcat'),
                cat_id(category.list.join('|')).alias('genre'),
                cat_id(clean_title).alias('book'),
                cat_id(title.str.extract(r'\(([^\)]{4,})\)',
                    1).str.to_lowercase().str.replace(r'(\s*((book|volume|vol\.|#)\s*)?\d+)\s*$', '')).alias('series'))


def static_base(prod, groups):
    title = pl.col('title').fill_null('')
    brand = pl.col('brand').fill_null('')
    desc = pl.col('description').fill_null('')
    cat = pl.col('category').list.join('|').fill_null('')
    price = pl.col('price')
    cents = (price*100).round(0).cast(pl.Int32)%100
    def n(x):
        return x.str.len_chars()
    f = prod.select(pl.col('product_id').alias('pid'), price, cents.alias('cents'),
        (cents%10).alias('lastcent'), cents.is_in([0, 49, 50, 95, 99]).alias('roundprice'),
         pl.len().over('price').alias('price_freq'),
         pl.col('category').list.len().alias('cat_len'), cat.str.contains('amp;').alias('amp_cat'),
         n(title).alias('titlelen'), n(desc).alias('desclen'), n(brand).alias('brandlen'),
         brand.str.starts_with('Visit Amazon').alias('visit'),
         title.str.contains('(?i)book|vol[ume]*|series|novel|saga').alias('multi'),
             title.str.contains('(?i)edition|textbook|guide|manual|study|handbook').alias('ed'),
         title.str.contains('(?i)christmas|holiday|santa|advent').alias('xmas'),
         title.str.contains('(?i)kindle|ebook|audio').alias('kindle'),
         title.str.contains('(?i)paperback|hardcover').alias('paper'),
         title.str.contains('(?i)box|collection|bundle|boxed|set ').alias('box'),
         title.str.count_matches(r'\d').alias('numbers'), title.str.count_matches('amp;|&quot;|&#').alias('html'),
         title.str.extract(r'((?:19|20)\d\d)', 1).cast(pl.Int32).alias('titleyear'),
         desc.str.count_matches('(?i)amazon|times|best.?sell|award|bestseller').alias('award'),
         desc.str.count_matches(r'<|amp;|&quot;|&#').alias('desc_html'),
         desc.str.extract(r'((?:19|20)\d\d)', 1).cast(pl.Int32).alias('descyear'),
         pl.len().over('description').alias('desc_freq'),
             pl.len().over('title').alias('title_freq'), pl.len().over('brand').alias('brand_freq'))
    return f.hstack(groups.select('cat', 'subcat', 'genre',
        *[pl.len().over(col).alias(col + '_freq') for col in groups.columns])).cast(pl.Float32).fill_null(-1)
