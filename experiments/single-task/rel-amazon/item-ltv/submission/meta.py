"""Features of books, including keys for grouping editions and series."""
import html

import pickle
import numpy as np
import pandas as pd
import polars as pl
from data import products, CACHE

def clean(x):
    return x.fillna('').str.lower().str.replace('&amp;', '&', regex=False)
def keys(seq):
    return pd.factorize(seq)[0].astype('int32')

def groupkeys(seq):
    z = seq.mask(seq.str.len()<3)
    arr = keys(z);m = arr == -1
    arr[m] = arr.max()+1+np.arange(m.sum())
    return arr

def metadata():
    path = CACHE/'meta.pkl'
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)
    p = products();n = len(p)
    title = clean(p.title)
    brand = p.brand.map(html.unescape).str.replace(r"^Visit Amazon's (.*) Page$", r'\1', regex=True)
    # Collapse variants of a name differing in case, spaces or punctuation.
    aut = brand.str.lower().str.replace('[^a-z0-9]', '', regex=True)
    cat = clean(p.category.str[1])
    sub = clean(p.category.str[2])
    last = clean(p.category.str[-1])
    paren = title.str.extract(r'\(([^()]*)\)', expand=False).fillna('')
    series = paren.str.replace(r'\b(book|volume|vol\.?|part|novel|series|trilogy|the|of|a|an|in|one|two|three|four|five|six|seven|eight|nine|ten)\b|[\d\W]+', '', regex=True)
    sg = (series+'_'+aut).where(series.str.len() >= 3, '')
    main = title.str.split(r'[:(\[]', n=1, regex=True).str[0].str.replace(r'[^a-z0-9]', '', regex=True)
    k = dict(author=groupkeys(aut), series=groupkeys(sg), same=groupkeys(main), cat=keys(cat), sub=keys(cat+' - '+sub), last=keys(last),
           paren=groupkeys(series))
    def size(g):
        return np.bincount(g)[g]
    cent = np.rint(100*p.price).astype(int).values
    a = { 'id':p.product_id, 'price':p.price, 'cents':cent%100, 'price_n':size(keys(cent)),
        'priced':np.isin(cent%100, [99, 49, 95, 0, 50]), 'p99':cent%100 == 99,
        'page':p.brand.str.startswith("Visit Amazon's"), 'authorlen':brand.str.len(),
        'authsize':size(k['author']), 'sersize':size(k['series']), 'mainsize':size(k['same']), 'parensize':size(k['paren']),
        'catlen':p.category.str.len().fillna(0), 'amp':p.category.str[1].fillna('').str.contains('&amp;'),
        'cat':k['cat'], 'sub':k['sub'], 'lastcat':k['last'], 'ncat':size(k['cat']), 'nsub':size(k['sub']), 'nlast':size(k['last']),
        'fiction':cat.str.contains('literature|mystery|fiction|romance|teen|lesb'), 'child':cat.str.contains('children'),
        'romance':cat.str.contains('romance')|sub.str.contains('romance'), 'novels':cat.str.contains('literature|mystery'),
        'health':cat.str.contains('health|self-help|business'), 'craft':cat.str.contains('craft|cook|photography'),
        'faith':cat.str.contains('christian|religion'), 'tech':cat.str.contains('medical|law|reference|computer|science & math|engineering'),
        'thrill':cat.str.contains('mystery')|sub.str.contains('mystery|thriller'), 'teen':cat.str.contains('teen'),
        'sf':cat.str.contains('science fiction')|sub.str.contains('science fiction|fantasy'),
        'titlelen':title.str.len(), 'mainlen':main.str.len(), 'parenlen':paren.str.len(),
        'title_words':title.str.count(r'\w+'), 'tnum':title.str.count('[0-9]'),
        'volume':title.str.extract(r'(?:book|volume|vol\.?|part|#)\s*(\d{1,2})\b', expand=False).astype(float).fillna(0),
        'tyear':title.str.extract(r'\b(20[0-2]\d)\b', expand=False).astype(float).fillna(0),
        'desc_null':p.description.isna(),
    }
    title_words = {'xmas':'christmas|santa|advent\\b|noel|thanksgiving|holiday|xmas|valentine|easter|halloween',
                 'diet':'diet|weight|fit(ness)?\\b|health|cook|paleo|sugar|keto',
                 'cal':'calendar|planner|journal|diary|devotional', 'color':'coloring|colouring',
                 'guide':'guide|edition|manual|textbook|workbook|study|handbook|test|review|course',
                 'series':'trilogy|series|chronicles|saga|novella|mystery|stories|book| vol|volume',
                 'novel':'novel', 'romance':'romance|love|heart|lover|lovers|desire',
                 'box':'box|boxed|set|collection|omnibus|bundle|anthology',
                 'audio':'large print|thorndike|audio|\\bcd\\b|unabridged|paperback|hardcover',
                 'bracket':'\\[', 'edition':'edition|edition\\b|special|anniversary|classic|revised',
                 'media':'film|movie|tv |screen|television|tie.in'}
    desc_words = {'publish':r'publishers weekly|kirkus|booklist|library journal|bookpage|school library|horn book|bookreporter|slj\b',
                'starred':r'starred review|starr?ed|\bstars?\b', 'amazon':r'amazon|kindle|goodreads|audible',
                'best':r'best.?sell|million|copies|no\. 1|# ?1|number one|number 1|sold',
                'top':r'best.?sell|million|copies|# ?1', 'times':r'new york times|nyt\b|usa today|york times|new york\b|times best',
                'press':r'post\b|wall street|daily\b|entertainment|magazine|journal|weekly|los angeles|boston|new yorker|guardian|tribune|cbs|people\b|today|washington|forbes|npr',
                'award':r'award|prize|winner|winning|bestseller|\bbest\b|finalist|honor',
                'media':r'television|tv\b|film|movie|cinema|motion picture', 'web':r'www|\.com|visit|facebook|twitter|find out',
                'fiction':r'\bnovel|\bfiction|suspense|romance|thriller|series|mystery|trilogy|debut',
                'quote':r'"|--|&quot;', 'html':r'<', 'bold':r'<b>|<strong>', 'num':r'[0-9]',
                'italics':r'<i>|<em>', 'bang':r'!', 'recent':r'\b201[5-9]\b', 'isbn':'isbn|paperback|hardcover|edition|print'}
    df = pl.DataFrame({'t':title, 'd':p.description.fillna('')}).with_columns(pl.col('d').str.to_lowercase())
    text = df.select([*[pl.col('t').str.contains(v).alias('t_'+u) for u, v in title_words.items()],
        *[pl.col('d').str.count_matches(v).alias('d_'+u) for u, v in desc_words.items()],
        pl.col('d').str.len_chars().alias('desclen'), pl.col('d').str.count_matches(' ').alias('d_words')])
    a.update({c:text[c].to_numpy() for c in text.columns})
    # Local catalog profile. ISBNs are grouped into publishers and imprints.
    for key in ['fiction', 'price', 'page', 'titlelen', 'authsize']:
        a['near_'+key] = pd.Series(a[key]).clip(upper=100).rolling(33, center=True, min_periods=1).mean()
    a = pd.DataFrame(a, dtype='float32')
    with open(path, 'wb') as f:
        pickle.dump((a, k), f, protocol=5)
    return a, k
