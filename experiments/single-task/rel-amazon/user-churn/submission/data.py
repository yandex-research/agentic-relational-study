"""Read the RelBench database. Days are relative to the beginning of 2008."""
from pathlib import Path
from datetime import date, timedelta
import time
import polars as pl

DATA = Path('/input/relbench/rel-amazon')
START = date(2008,1,1)
VAL = (date(2015,10,1)-START).days
TEST = (date(2016,1,1)-START).days
PERIOD = 91

def asdate(t):
    return START + timedelta(days=int(t))

c = pl.col

def dense_id(col):
    return col.rank('dense')-1


def products():
    p = pl.read_parquet(DATA/'db/product.parquet').sort('product_id')
    def cat(i):
        return c('category').list.get(i,null_on_oob=True).fill_null('').str.replace_all('&amp;','&')
    p = p.with_columns(cat(1).alias('genre'),cat(2).alias('subgenre'),
                       c('brand').str.replace(r"^Visit Amazon's (.*) Page$", '$1').str.to_lowercase().alias('author'))
    p = p.with_columns(pl.when(c('author').str.len_bytes()>1).then(c('author')).otherwise(c('product_id').cast(pl.String)).alias('author'))
    tt = c('title').str.to_lowercase()
    return p.select(
        pid=c('product_id'), price=c('price').clip(0,1000),
        brand=dense_id(c('author')), nbrand=pl.len().over('author'),
        cat=dense_id(c('genre')), subcat=dense_id(c('subgenre')),
        titlelen=tt.str.len_bytes(), desclen=c('description').fill_null('').str.len_bytes(),
        series=tt.str.contains(r'\b(book|series|novel|volume|vol\.|trilogy|mystery)\b|\#\d|\('),
        xmas=tt.str.contains(r'christmas|holiday|santa'),
        fic=c('genre').str.contains('Fiction|Romance|Mystery|Teen'),
        child=c('genre').str.contains('Children'),
        romance=(c('genre')=='Romance'),
        christ=c('genre').str.contains('Christian|Religion'),
        mystery=c('genre').str.contains('Mystery'),
        health=c('genre').str.contains('Health|Self-Help'),
    )


def customers():
    u = pl.read_parquet(DATA/'db/customer.parquet').sort('customer_id').fill_null('')
    s=c('customer_name')
    lo=s.str.to_lowercase()
    fn=lo.str.extract('^([a-z]+)',1).fill_null('')
    u = u.with_columns(fn.alias('fn'),lo.alias('lo'))
    return u.select(
        uid=c('customer_id'), nlen=s.str.len_bytes(), namazon=(s=='Amazon Customer'),
        nkindle=(s=='Kindle Customer'), nupper=s.str.count_matches('[A-Z]'),
        nwords=s.str.count_matches(r'\S+'), ndigit=s.str.count_matches(r'[0-9]'),
        nread=lo.str.contains('book|review|read|author|write|page|kindle|novel|librar|romance|fiction|literary'),
        nfreq=pl.len().over('lo'), nfirstfreq=pl.len().over('fn'),
        nameid=dense_id(c('fn')),
    )


def reviews(end):
    # Stateless per-review processing. Each summary can be manually written,
    # a star rating, or a truncated copy of the review body.
    raw=pl.scan_parquet(DATA/'db/review.parquet').filter(c('review_time').dt.date() <= asdate(end)).fill_null('')
    s=c('summary')
    a=c('review_text')
    lo=c('text')
    review=raw.with_columns(a.str.to_lowercase().alias('text')).select(
        uid=c('customer_id'), pid=c('product_id'), day=(c('review_time').dt.date()-START).dt.total_days(),
        rating=c('rating'), ver=c('verified'),
        nchar=a.str.len_bytes(), words=a.str.count_matches(r'\S+'),
        upper=a.str.count_matches('[A-Z]'), punct=a.str.count_matches('[!.,?:]'),
        excl=a.str.count_matches('!'), line=a.str.count_matches('\n'),
        digits=a.str.count_matches('[0-9]'),
        summ=s.str.len_bytes(), star=s.is_in(['Five Stars','Four Stars','Three Stars','Two Stars','One Star']),
        autohead=(s.str.ends_with(' ...') | (s.str.slice(0,14)==a.str.slice(0,14))),
        reading=lo.str.contains(r'read|novel|character|story|plot'),
        more=lo.str.contains(r'author|series|next|another|sequel|wait to|look(ing)? forward'),
        nextbook=lo.str.contains(r'next|sequel|wait to|look(ing)? forward|more of|rest of the series'),
        arc=lo.str.contains(r'honest|in exchange|arc\b|netgalley|net galley|provided|free copy|complimentary|received.*review|blog|goodreads'),
        kindle=lo.str.contains(r'kindle|unlimited|e-?book|audible|audio'),
        gift=lo.str.contains(r'grand|daughter|my son|gift|present|my (kids|child)|christmas|year old|birthday|my wife|my husband'),
        shipping=lo.str.contains(r'condition|arrived|described|shipping|delivery|shipped|seller|service|deliver|transaction|item'),
        school=lo.str.contains('textbook|school|course|class |student|teacher'),
        pos=lo.str.contains('love|great|excellent|amazing|enjoy|beautiful|perfect'),
        firstperson=lo.str.contains(r'(?-u)\b(i|my|me)\b'),
        texthash=(a.hash(seed=37)%16000001), headhash=(s.hash(seed=38)%16000001),
    ).collect()
    return review.sort(['uid','day','pid','texthash','headhash','rating','ver'])


def init(end):
    tables={}
    for key,fn in [('Product',products),('Customer',customers),('Review',lambda: reviews(end))]:
        start=time.time()
        df=fn()
        tables[key]=df
        print(key,df.shape,round(time.time()-start,1),'s',flush=True)
    return tables
