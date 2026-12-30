"""Per-record transformations of the three base tables (no target information)."""
import os
os.environ.setdefault('POLARS_MAX_THREADS','12')
import datetime
from pathlib import Path
import time
import numpy as np
import polars as pl

BASE = Path('/input/relbench/rel-amazon')
DB = BASE / 'db'
TASK = BASE / 'tasks/user-ltv'
ORIGIN = datetime.date(2008,1,1)
VAL = datetime.date(2015,10,1)
TEST = datetime.date(2016,1,1)

def day(d):
    return (d - ORIGIN).days


def static_customers():
    c=pl.read_parquet(DB/'customer.parquet').sort('customer_id')
    name=pl.col('customer_name').fill_null('').str.to_lowercase()
    return c.select(name.str.len_bytes().alias('name_len'),
        name.str.count_matches(' ').alias('n_spaces'),
        name.str.contains('book|review|read|author|writer|blog|novel|librar|vine').alias('book_name'),
        name.str.contains('amazon|kindle|customer|anonymous').alias('anon'),
        name.str.contains(r'[0-9]').alias('num'),
        name.str.contains(r'[.\'\!?@~,&()_:/-]').alias('punc'),
        pl.len().over('customer_name').alias('freq'))


def products():
    p=pl.read_parquet(DB/'product.parquet',columns=['product_id','category','price','brand','title']).sort('product_id')
    cat=pl.col('category').list.get(1,null_on_oob=True).fill_null('').str.replace_all('&amp;', '&')
    subcat=pl.col('category').list.get(2,null_on_oob=True).fill_null('').str.replace_all('&amp;', '&')
    title=pl.col('title').fill_null('')
    brand=pl.col('brand').fill_null('').str.to_lowercase()
    p=p.with_columns(cat.alias('cat'),subcat.alias('subcat'),brand.alias('brand'),title.alias('title'))
    def code(k):
        return pl.col(k).rank('dense').alias(k)
    def ind(s,k):
        return cat.str.contains(s).alias(k)
    return p.select(code('cat'),code('subcat'),code('brand'),pl.col('price'),
        pl.col('price').clip(2,42).mean().over(['cat','subcat']).alias('catprice'),
        pl.len().over('brand').alias('books'),brand.str.starts_with('visit amazon').alias('visit'),
        title.str.len_bytes().alias('ntitle'),
        title.str.contains(r'(?i)book [0-9]|volume|vol\.|#\d|series|trilogy|part [1-9]|\(.{1,35}\)').alias('series'),
        title.str.contains(r'(?i)\bnovel\b').alias('novel'),
        ind('Romance','romance'),ind('Children','child'),ind('Literature','literature'),
        ind('Science Fiction|Graphic Novels|Thriller|Teen','genre'),ind('Christian|Religion','religion'),
        ind('Hobbies|Arts|Cookbook|Self-Help|Travel|Health','hobby'))


def events(date):
    rev=pl.scan_parquet(DB/'review.parquet').filter(pl.col('review_time')<=pl.lit(date).cast(pl.Datetime('ns')))
    t=pl.col('review_text').fill_null('')
    l=t.str.to_lowercase()
    summary=pl.col('summary').fill_null('')
    def hit(r,k):
        return l.str.contains(r).alias(k)
    # Use simple style / intent cues. Work in reasonably short chunks to limit memory.
    return rev.select(pl.col('customer_id').cast(pl.Int32),pl.col('product_id').cast(pl.Int32),
        (pl.col('review_time').cast(pl.Date)-ORIGIN).dt.total_days().cast(pl.Int32).alias('d'),
        'rating','verified',t.str.len_bytes().alias('rlen'),summary.str.len_bytes().alias('slen'),
        summary.str.contains('^(One Star|(Two|Three|Four|Five) Stars)$').alias('stars'),
        hit(r'\barc\b|honest (review|opinion)|unbiased|free (copy|book)|copy.*(review|provided|exchange)|provided.*(book|review|copy)|net ?galley|in exchange|review copy|complimentary','arc'),
        hit(r'goodreads|\bblog|www\.|http:|posted|originally|reviewed by|\breviews\b|\.com\b|reviewer','blog'),
        hit(r'\bseries|\bsequel|\bnext (one|book|installment)|can.t wait|cannot wait|looking forward|\btrilogy|books in|next in','series'),
        hit(r'\bkindle|\baudio|unlimited|e-?book|ku\b','kindle'),
        hit(r'gift|bought|present|my (son|daughter|grand|child|kid|nephew|husband|wife)|purchased|christmas','gift'),
        hit(r'\bauthor|\bcharacter|story.?line|\bplot|\bprotagonist|\bheroine|\bromance|\bnovel','fiction'),
        hit(r'\bread|\blibrary|\bbooks','read'),
        t.str.contains(r'!').alias('excl'),t.str.contains(r'\n').alias('para'),
        t.str.contains(r'[a-z]').not_().alias('caps'),
        (t.str.count_matches(r'\s')+1).alias('words'),
        t.hash(seed=195).mod(2**23).alias('text_id'),
        ).collect(engine='streaming').sort(['customer_id','d','product_id','text_id'])


def as_array(table):
    return table.select(pl.all().cast(pl.Float32)).to_numpy(order='c')


def prepare(date,folder):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    t=time.time()
    for key, f in [('cust',static_customers),('prod',products),('events',lambda:events(date))]:
        tb=f()
        print(key, tb.shape, tb.columns, 'seconds:',round(time.time()-t,1), flush=True)
        np.save(folder/(key+'.npy'),as_array(tb))
        del tb
    (folder/'asof').write_text(str(date))

