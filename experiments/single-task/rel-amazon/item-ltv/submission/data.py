"""Input tables, per-review attributes (prior to any grouping over time)."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '12')
import numpy as np
import polars as pl
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
import time

DB = Path('/input/relbench/rel-amazon')
CACHE = Path(os.environ.get("AMAZON_WORK", "/work/cache"))
CACHE.mkdir(exist_ok=True, parents=True)
START = pd.Timestamp('2008-01-01')
def day(t):
    return (pd.Timestamp(t)-START).days
def date(t):
    return (START+pd.Timedelta(days=int(t))).date().isoformat()
TEST = day('2016-01-01')
VAL = day('2015-10-01')

def products():
    p = pd.read_parquet(DB/'db/product.parquet')
    p['product_id'] = p.product_id.astype(int)
    assert np.array_equal(p.product_id, np.arange(len(p)))
    return p

# See whether a review is about an advance/early copy, mentions promotion or
# a seasonal occasion, etc.; no vocabulary fitting is required on reviews.
TX_FLAGS = {
    'arc':r'\barc\b|\barcs\b|net\s?galley|edelweiss|advance[sd]? (reader|review|copy)|early copy|pre-release|prepublication|prior to (its |the )?(release|publication)',
    'free':r'exchange for|honest review|unbiased review|honest opinion|review copy|complimentary|provided (to )?me|provided by|sent (to )?me|copy.{0,15}publisher|given.{0,10}copy|book.{0,15}free of charge|free.{0,10}copy|received.{0,12}copy',
    'promo':r'kindle first|kindle unlimited|bookbub|book bub|bookgorilla|prime member|prime lending|free on|for free|99 cent|\bfree (kindle|book|download|read|e-?book)|\.99\b|kindle deal|freebie',
    'kindle':r'kindle|e-book|ebook|e-reader|electronic version|download',
    'gift':r'gift|grand(child|daughter|son)|christmas|present for|bought (this|it) for',
    'movie':r'film|movie|television|tv series|tv show|\btv\b|\bhbo\b|starz',
    'series':r'\bseries\b|next book|next one|next installment|can.t wait|cliffhanger|trilogy|sequel|\bprequel\b',
    'author':r'by this author|\bfan\b|his books|her books|this writer|favorite author',
    'wait':r'pre.{0,1}order|waiting for|waited|anticipated|release day|day it (came|was)|long awaited',
    'audio':r'audio|audible|narrat(or|ion)|listen(ed|ing) to',
    'school':r'school|\bclass\b|textbook|college|student|\bteacher|curriculum|grade ',
    'quality':r'condition|shipping|delivery|transaction|arrived|described|seller|service',
    'best':r'\bbest\b|favorite|must read|five stars|\b5 stars|excellent|amazing|awesome|wonderful',
    'rec':r'recommend|couldn.t put|hard to put|could not put|page.turner|\bmust read\b',
    'hype':r'book club|best.?seller|book group|reviews|recommend(ed|ation)|hype',
    'bang':r'!',
}

def make_reviews(path):
    tic = time.time(); frames = []
    for i, b in enumerate(pq.ParquetFile(DB/'db/review.parquet').iter_batches(300000)):
        f = pl.from_arrow(b).with_columns([
            pl.col('review_text').fill_null('').str.to_lowercase().alias('tx'),
            pl.col('summary').fill_null('').str.to_lowercase().alias('s')])
        sel = f.select([
            (pl.col('review_time').dt.date() - pl.lit(START.date())).dt.total_days().cast(pl.Int32).alias('day'),
            pl.col('product_id').cast(pl.Int32).alias('p'),
            pl.col('customer_id').cast(pl.Int32).alias('u'),
            pl.col('rating').cast(pl.UInt8), pl.col('verified').cast(pl.UInt8),
            pl.col('tx').str.len_bytes().clip(0, 65535).cast(pl.UInt16).alias('len'),
            pl.col('s').str.len_bytes().clip(0, 255).cast(pl.UInt8).alias('slen'),
            pl.col('s').str.contains('^(one star|two stars|three stars|four stars|five stars)$').cast(pl.UInt8).alias('star'),
            *[pl.col('tx').str.contains(regex).cast(pl.UInt8).alias(k) for k, regex in TX_FLAGS.items()]
        ]);frames.append(sel)
        if i%10 == 0:
            print('review batch', i, round(time.time()-tic, 1), flush=True)
    # Sorting by time lets us slice prefix windows easily and independently.
    x = pl.concat(frames).sort(['day', 'p', 'u', 'len', 'rating', 'verified', 'slen'], maintain_order=True)
    x.write_parquet(path, compression='lz4')
    print('review data ready', round(time.time()-tic, 1), flush=True)

def reviews(end=TEST):
    path = CACHE/'reviews.pq'
    if not path.exists():
        make_reviews(path)
    return pl.read_parquet(path).filter(pl.col('day') <= end)
