"""Additional review attributes for detecting pre-release buzz, promotions and editions."""
from data import DB, CACHE

import polars as pl
import pyarrow.parquet as pq
import time

TEXT2 = {
    'first':r'kindle first|first reads|amazon first|prime (book|pick|choice)|free selection|prime.{0,20}(free|monthly)|free.{0,20}prime',
    'unlim':r'kindle unlimited|unlimited kindle|\bku\b|\bku\s|unlimited program',
    'deal':r'bookbub|book bub|bookgorilla|deal of the day|99 cents?|daily deal|free download|when it was free|free on (amazon|kindle)|was on sale|freebie',
    'advance':r'arc\b|advance|before (the |its )?(publication|release)|galley|pre-release|prerelease|publish date|release date|publisher.{0,15}review',
    'classic':r'years ago|first read|read before|many times|read this again|read it again|re.?reading|as a child|when i was|old favorite|\bclassic|remember reading',
    'tie':r'theater|theatre|motion picture|series on|star[z]|hbo|made into|screen|film|movie',
    'print':r'edition|print|paperback|hardback|hardcover|hard cover|binding|large print|format|version|physical copy',
    'radio':r'radio|tv|television|show|\bfox\b|facebook|interview|\bcbs\b|oprah|magazine|\bbest.seller|new york times',
    'holiday':r'christmas|halloween|holiday|easter|valentine|new year|vacation|summer|gift',
    'friends':r'friend|recommended|recommendation|family member|bookclub|book club|reading group|for my',
    'sequel':r'sequel|prequel|next book|next (one|installment|volume)|waiting for|can.t wait|can not wait|cannot wait|next in|cliffhanger',
    'anticipate':r' waited|waiting|finally|looking forward|looked forward|pre.order|preorder|release day|anticipat|been a fan|big fan|avid fan|longtime fan',
    'recent':r'new book|first time|recently|months ago|this year|last month|just (got|read|bought|finished)|latest',
    'impact':r'should read|everyone|must read|eye.open|don.t miss|never forget|a must|changed my life|inspiring|gripping|powerful|impact|mind.blown|addict',
}

def more_text():
    path = CACHE/'more.pq'
    if path.exists():
        return pl.read_parquet(path)
    frames = [];tic = time.time()
    for i, b in enumerate(pq.ParquetFile(DB/'db/review.parquet').iter_batches(300000)):
        f = pl.from_arrow(b).with_columns([
            pl.col('review_text').fill_null('').str.to_lowercase().alias('tx'),
            pl.col('summary').fill_null('').str.to_lowercase().alias('s')])
        sel = f.select([
            pl.col('review_time').alias('day'),
            pl.col('product_id').cast(pl.Int32).alias('p'),
            pl.col('customer_id').cast(pl.Int32).alias('u'),
            pl.col('rating').cast(pl.UInt8), pl.col('verified').cast(pl.UInt8),
            pl.col('tx').str.len_bytes().clip(0, 65535).cast(pl.UInt16).alias('len'),
            pl.col('s').str.len_bytes().clip(0, 255).cast(pl.UInt8).alias('slen'),
            *[pl.col('tx').str.contains(regex).cast(pl.UInt8).alias(k) for k, regex in TEXT2.items()]
        ]);frames.append(sel)
        if i%20 == 0:
            print('review keywords', i, round(time.time()-tic, 1), flush=True)
    x = pl.concat(frames).sort(['day', 'p', 'u', 'len', 'rating', 'verified', 'slen'], maintain_order=True).select(list(TEXT2))
    x.write_parquet(path, compression='lz4')
    return x
