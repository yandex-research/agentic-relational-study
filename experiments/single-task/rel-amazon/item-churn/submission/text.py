import polars as pl
from data import WORK, load_raw, log, review_columns, to_date

KEYWORDS = {
 'arc':['netgalley', 'net galley', 'in exchange', 'honest review', 'honest opinion', 'honest feedback',
     ' arc ', 'advanced copy', 'advance copy', 'advance reader', 'advanced reader', 'received a copy',
     'unbiased', 'for review', 'review copy', 'review purposes', 'free copy', 'complimentary',
     'from the publisher', 'sent me', 'provided to me', 'early copy', 'goodreads giveaway', 'review for',
     'was given', 'given to me', 'blog tour', 'review on behalf', 'voluntarily', 'review this book'],
 'free':['for free', 'was free', 'free book', 'free on', 'freebie', 'got it free', 'got this free',
     'downloaded', 'kindle unlimited', 'promotion', 'bargain', 'bookbub', 'book bub', 'borrowed',
     'free download', '$0.', ' 99 cent', 'free kindle'],
 'ebook':['e-book', 'ebook', 'kindle', 'e-reader', 'ereader', 'nook', 'e reader', 'ipad', 'audiobook',
     'audible', 'audio book'],
 'gift':['gift', 'present for', 'christmas', 'grandson', 'granddaughter', 'grandchild', 'grandkid',
     'nephew', 'niece', 'for my', 'gave it', 'gave this', 'as a present', 'purchased for', 'bought for'],
 'holiday':['christmas', 'santa', 'easter', 'pumpkin', 'halloween', 'summer read', 'holiday',
     'thanksgiving', 'seasonal', 'valentine', ' new year'],
 'school':['school', 'teacher', 'course', 'class ', 'class.', 'college', 'textbook', 'required',
     'student', 'assignment', 'semester', 'studying', 'curriculum', 'exam', 'university', 'professor', 'grade '],
 'shipping':['condition', 'arrived', 'fast delivery', 'on time', 'shipment', 'seller', 'shipped',
     'shipping', 'brand new', 'transaction', 'as described', 'used book', 'prompt delivery', 'fast service',
     'came in', 'purchase', 'price', 'timely', 'was delivered', 'received it', 'received the'],
 'classic':['classic', 'years ago', 'changed my life', 'every year', 'old favorite', 'childhood',
     'grew up', 'remember', 'had this book', ' read it again', 'another copy', 'lost my', 'as a child',
     'read many times', 'as a kid', 'old copy'],
 'seriesw':['series', 'next book', 'sequel', 'cliffhanger', 'cliff hanger', 'installment', 'instalment',
     'trilogy', 'book 1', 'book 2', 'other books', 'previous book', 'latest book', 'next one'],
 'excited':["can\'t wait", 'cant wait', 'cannot wait', 'looking forward', 'must read', 'must have',
     'highly recommend', 'could not put', "couldn\'t put", 'page turner', 'page-turner', 'highly recommended'],
 'authorw':['the author', 'by this author', 'new author', 'first time', 'debut', 'well written',
     'well-written', 'authors', 'writing style'],
 'kid':['kid', 'daughter', 'toddler', 'baby', 'children', ' son ', 'child', 'year old', 'little one',
     'year-old', 'picture book'],
 'format':['illustrations', 'paperback', 'hardcover', 'hardback', 'binding', 'print', 'quality',
     'pictures', 'photograph', 'coloring', 'recipes', 'reference', 'information', 'illustrated', 'images',
     'step by step', 'instruction', 'useful', 'diagrams'],
}


def with_text(end):
    path = WORK/f'text{end}.parquet'
    if path.exists():
        return pl.read_parquet(path)
    log('Reading review text', to_date(end))
    text = pl.col('review_text').fill_null('')
    summary = pl.col('summary').fill_null('')
    raw = load_raw(end).select(*review_columns(), text.alias('txt'), summary.alias('smy')).collect()
    log('Transforming text', len(raw))
    text = pl.col('txt')
    summary = pl.col('smy')
    out = []
    for i, batch in enumerate(raw.iter_slices(1000000)):
        log('text batch', i)
        batch = batch.with_columns(pl.concat_str([text, summary], separator=' ').str.to_lowercase().alias('alltext'))
        x = pl.col('alltext')
        frame = batch.select('p', 'u', 'd', 'r', 'v',
            (text.str.len_bytes() + 1).log().alias('loglen'), (summary.str.len_bytes() + 1).log().alias('log_smy'),
            summary.is_in(['One Star', 'Two Stars', 'Three Stars', 'Four Stars', 'Five Stars']).alias('stars'),
            text.str.contains('!', literal=True).alias('exc'),
            text.str.contains('<a|<br|<div|<img').alias('htmlr'),
            (text.str.len_bytes() < 30).alias('short'), (text.str.len_bytes() > 750).alias('long'),
            *[x.str.contains_any(v).alias(k) for k, v in KEYWORDS.items()])
        out.append(frame.with_columns(pl.exclude('p', 'u', 'd', 'v', 'r').cast(pl.Float32)))
    del raw
    R = pl.concat(out, rechunk=True).sort('p', 'd', 'u', 'r', 'v', 'loglen')
    R.write_parquet(path, compression='lz4')
    log('text cached', path)
    return R
