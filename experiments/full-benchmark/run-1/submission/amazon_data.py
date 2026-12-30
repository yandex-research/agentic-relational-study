"""Book, reviewer and review attributes for the Amazon forecasts."""
from common import *
import pyarrow.parquet as pq
from types import SimpleNamespace
C = pl.col
B = Bench('amazon')
UID = 'customer_id'
PID = 'product_id'
D0 = pd.Timestamp('2008-01-01')
DAY = pd.Timedelta(1, 'D')


def day(t):
    return int((t - D0) / DAY)


def reviews():
    f = pq.ParquetFile(B.db / 'review.parquet')
    pieces = []
    # Extract text statistics in batches; the DB includes long excerpts, so
    # only use up to the first several hundred characters for word indicators.
    for i, batch in enumerate(f.iter_batches(batch_size=131072)):
        d = pl.from_arrow(batch).filter(C('review_time') <= B.cut.to_pydatetime())
        d = d.with_columns(C('review_text').fill_null(''), C('summary').fill_null(''))
        d = d.with_columns(t=C('review_text').str.slice(0, 600).str.to_lowercase())
        s = C('summary')
        q = C('t')
        data = d.select(C(UID).cast(pl.Int32), C(PID).cast(pl.Int32), C('review_time'), C('rating'),
            C('verified').cast(pl.Int8),
              C('review_text').str.len_chars().clip(0, 30000).cast(pl.Int16).alias('txtlen'),
              s.str.len_chars().clip(0, 1000).cast(pl.Int16).alias('sumlen'),
              q.str.count_matches(' ').clip(0, 255).cast(pl.UInt8).alias('words'),
              q.str.count_matches(r'!').clip(0, 99).cast(pl.Int8).alias('excite'),
              q.str.count_matches(r'[.,;:\?]').clip(0, 99).cast(pl.Int8).alias('punct'),
              **{k: v.cast(pl.Int8) for k, v in {
                'stars': s.str.contains(r'^(One Star|Two Stars|Three Stars|Four Stars|Five Stars)$'),
                'trunc': s.str.ends_with('...'),
                'line': q.str.contains('\n'),
                'gift': q.str.contains(r'gift|grand|month.old|daughter|son |son\b|children|child |kids|christmas|present|my (baby|wife|husband|boy|girl|nephew|niece)'),
                'free': q.str.contains(r'received|netgalley|in exchange|free |arc |honest review|copy (of|from)|provided|review copy|disclaimer'),
                'series': q.str.contains(r'next|series|sequel|installment|another (great|good)|trilogy|can.t wait|more from|more of|first book'),
                'delivery': q.str.contains('delivery|shipp|came |fast|arrived|condition|as describ|on time|transaction|packag|seller|service'),
                'school': q.str.contains('school|class|textbook|college|student|reference|teacher|course|studying'),
                'love': q.str.contains('love|great|excellent|wonderful|favorite|awesome|amazing|perfect'),
                'read': q.str.contains('read|character|story|author'),
                'digital': q.str.contains('kindle|ebook|e-book|audible|audio|narrat'),
                'simple': q.str.contains(r'^\w+[. !]{0,3}$'),
                'identical': (s == C('review_text')),
                'number': q.str.contains(r'\d')}.items()})
        pieces.append(data)
        if i % 20 == 0:
            log('text batch', i)
    df = pl.concat(pieces).sort(['review_time', UID, PID], maintain_order=True)
    return df


def load():
    review = reviews()
    log('read', review.shape)
    a = SimpleNamespace()
    a.t = review['review_time'].cast(pl.Date).to_numpy().astype('int32') - (D0 - pd.Timestamp('1970-01-01')).days
    a.u = review[UID].to_numpy()
    a.p = review[PID].to_numpy()
    a.rev = {k: review[k].to_numpy() for k in review.columns if k not in [UID, PID, 'review_time']}
    del review
    b = B.scan('product').sort(PID).collect()
    c = B.scan('customer').sort(UID).collect()
    a.nu = len(c)
    a.np = len(b)
    assert np.array_equal(b[PID].to_numpy(), np.arange(a.np)) and np.array_equal(c[UID].to_numpy(), np.arange(a.nu))
    nm = C('customer_name').fill_null('')
    a.names = {k: s.to_numpy() for k,
        s in c.select(namelen=nm.str.len_chars(), namecount=pl.len().over('customer_name'),
       kindle=nm.str.contains(r'(?i)kindle'), amazon=nm.str.contains(r'(?i)amazon'),
       reader=nm.str.contains(r'(?i)read|book|librar|review|liter|author'),
           customer=nm.str.contains(r'(?i)customer|user'),
       digits=nm.str.count_matches(r'\d'), capitals=nm.str.count_matches('[A-Z]'),
           spaces=nm.str.count_matches(' '), dotted=nm.str.count_matches(r'\.'),
       title=nm.str.contains(r'(?i)^mr|^dr|^prof|^rev'), initial=nm.str.contains('^[A-Z]\\.'),
       name0=nm.str.contains('(?i)mom|mum|grand|teacher|girl|wife|lady|queen')).to_dict().items()}
    cat = C('category')
    ct1 = cat.list.get(1, null_on_oob=True).fill_null('')
    ct2 = cat.list.get(2, null_on_oob=True).fill_null('')
    ti = C('title').fill_null('')
    low = ti.str.to_lowercase()
    au = C('brand').fill_null('')
    desc = C('description').fill_null('')
    pr = C('price')
    # Merge spelling variants in the byline, and find related editions.
    b = b.with_columns(author=au.str.replace(r"^Visit Amazon's ", '').str.replace(r' Page$',
        '').str.to_lowercase().str.replace_all('[^a-z]', ''),
        broad=ct1.str.replace_all('&amp;', '&'), fine=ct2.str.replace_all('&amp;', '&'),
        root=low.str.replace(r'[:(\[].*', '').str.replace_all('[^a-z0-9]', ''),
            titleid=low.str.replace_all('[^a-z0-9]', ''))

    def fact(k):
        ids, _ = pd.factorize(b[k].to_numpy())
        return ids.astype('int32')
    a.author = fact('author')
    a.broad = fact('broad')
    a.genre = fact('fine')
    a.book = fact('titleid')
    a.root = fact('root')
    ft = b.select('price', levels=cat.list.len(), html=ct1.str.contains('&amp;'), amp=ct1.str.contains('&'),
        brandlen=au.str.len_chars(), visit=au.str.starts_with('Visit Amazon'), titlelen=ti.str.len_chars(),
            words=ti.str.count_matches(' '), desclen=desc.str.len_chars(), descex=desc.str.count_matches('!'),
        titlecap=ti.str.count_matches(r'[A-Z]'), numbers=ti.str.count_matches(r'[0-9]'),
            firstyear=low.str.extract(r'\b(19[789]\d|20[012]\d)\b', 1).cast(pl.Int32, strict=False),
        titlefreq=pl.len().over('titleid'), rootfreq=pl.len().over('root'), authorfreq=pl.len().over('author'),
            cat2freq=pl.len().over('fine'),
        authorpr=pr.mean().over('author'), authorpstd=pr.std().over('author'), catpr=pr.mean().over('fine'),
            catfreq=pl.len().over('broad'),
        percentile=pr.rank('average').over('fine') / pl.len().over('fine'),
        ratecent=(pr * 100).round(0) % 100,
        **{'is_' + k: low.str.contains(reg) for k, reg in {
        'series': 'novel|book [0-9]|volume|vol\\.|series|trilogy|saga|mystery',
        'edition': 'edition|revised|update|version|annual|volume',
        'cd': 'audio|cd\\b|unabridged|casset|recording',
        'school': 'study|text|introduction|workbook|student|exam|college|dummies|school|algebra|teacher',
        'cook': 'cook|recipe|kitchen|diet|weight|nutrition',
        'xmas': 'christmas|santa |winter|holiday|thanksgiving|halloween',
        'calendar': 'calendar|planner|daily|201[0-9]|new year|365',
        'kid': 'child|kids|babies|toddler|school|picture book|year.old|little',
        'box': 'set|collection|boxed|complete|bundle',
        'comp': 'guide|manual|handbook|how to|training|programming|[0-9]th',
        'novel': 'a novel|: a |thriller|romance|fiction',
        'digit': '\\b[1-9]\\b', 'colon': ':', 'paren': r'\('}.items()},
        best=desc.str.contains('(?i)best.?sell|times best|best book|award|winner'),
        ref=desc.str.contains('(?i)edition|exercise|reference|student|school'),
        bookser=desc.str.contains('(?i)series|sequel|trilogy|volume|installment'),
        cate=C('broad').str.contains('Literature|Romance|Mystery|Fiction|Young Adult'),
        textbook=C('broad').str.contains('Textbook|Test Prep|Engineering|Business|Medical|Math|Computer'),
        children=C('broad').str.contains('Children'),
        christian=C('broad').str.contains('Christian|Religion'))
    a.product = {k: np.asarray(s.cast(pl.Float32).fill_null(-1).to_numpy()) for k, s in ft.to_dict().items()}
    a.price = b['price'].to_numpy()
    a.rev['price'] = a.product['price'][a.p]
    log('amazon loaded')
    return a
