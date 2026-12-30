"""Marketing and cross-mentions amongst static catalogue entries."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import pandas as pd
import polars as pl
import numpy as np
import html, pickle
from data import products, CACHE
from meta import metadata


def clean_text(s):
    return ' '+s.fill_null('').str.to_lowercase().str.replace_all(r'<[^>]+>', ' ').str.replace_all('&amp;', ' and ').str.replace_all('&', ' and ').str.replace_all(r'[^a-z0-9]+', ' ').str.strip_chars()+' '

def titles(p):
    s = pl.Series(p.title.map(html.unescape))
    return clean_text(s.str.replace(r'[:(\[].*$', '')).to_numpy()

def match(arr, descs, minimum, verbose=False):
    ok = np.array([len(v) >= minimum for v in arr])
    mp, pat = pd.factorize(arr[ok])
    keys = np.full(len(arr), -1, 'int32')
    keys[ok] = mp
    src = [];dst = []
    for i in range(0, len(descs), 600000):
        x = descs[i:i+600000].str.extract_many(pat.tolist(), overlapping=True)
        idx = np.repeat(np.arange(i, i+len(x)), x.list.len().to_numpy())
        tags = x.explode().drop_nulls().to_numpy()
        dst.append(pd.Index(pat).get_indexer(tags))
        src.append(idx)
        if verbose:
            print('matched', len(idx), len(tags), flush=True)
    return keys, np.concatenate(src), np.concatenate(dst)

def publicity():
    path = CACHE/'publicity.pkl'
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)
    m, k = metadata()
    p = products()
    n = len(p)
    title = titles(p)
    au = pl.Series(p.brand.map(html.unescape)).str.replace(r"^Visit Amazon's (.*) Page$", '${1}')
    author = clean_text(au).to_numpy()
    d = pl.Series(p.description)
    clean = clean_text(d)
    out = {};g = k['author']
    def add(k, v):
        out['pub_'+k] = np.asarray(v, 'float32')
    for j, key in enumerate([title, author]):
        prefix = ['t', 'w'][j]
        if j:
            key = np.where([v.count(' ')>2 for v in key], key, '')
        keys, idx, tags = match(key, clean, 8)
        nd = keys.max()+1
        def inv(x):
            return np.where(keys != -1, x[keys], 0.)
        add(prefix+'any', inv(np.bincount(tags, minlength=nd)))
        selfm = keys[idx] == tags
        add(prefix+'self', np.bincount(idx[selfm], minlength=n))
        add(prefix+'all', np.bincount(idx, minlength=n))
        pairs = pd.DataFrame({'tag':tags, 'pid':idx, 'g':g[idx]}).drop_duplicates(['tag', 'pid'])
        idx = pairs.pid.to_numpy()
        tags = pairs.tag.to_numpy()
        add(prefix+'unique', inv(np.bincount(tags, minlength=nd)))
        add(prefix+'dups', inv(np.bincount(keys[keys >= 0], minlength=nd)))
        same = pairs.drop_duplicates(['tag', 'g'])
        add(prefix+'authors', inv(np.bincount(same.tag, minlength=nd)))
        # Cross-mentions in descriptions of books by the same author
        vals = np.bincount(idx[keys[idx] == tags], minlength=n)
        gc = pairs.groupby(['tag', 'g']).size()
        hit = gc.reindex(pd.MultiIndex.from_arrays([keys, g]), fill_value=0).to_numpy()
        add(prefix+'same', hit-vals)
        promo = (m.d_top+m.d_press+m.d_times+m.d_award).to_numpy()
        add(prefix+'marketing', inv(np.bincount(tags, weights=promo[idx], minlength=nd)))
    # editorial reviews in descriptions
    lower = d.fill_null('').str.to_lowercase()
    patterns = {
        'blurbs':r'\bby\b|author of|wrote|also|novels|his books|her books',
        'smash':r'phenomen|blockbuster|sensational|sell.{1,6}copies|international|runaway|worldwide|smash|\bhit\b|success|millions?',
        'sales':r'\bmore than|\bmillion|copies|translations?|countries|languages|sold|in print',
        'best':r'#\s?1\b|\bno\.\s*1\b|number one|number 1|\bbest[ -]?selling',
        'nyt':r'new york times|nyt\b|new yorker|new york post|ny times',
        'press':r'wall street journal|la times|los angeles times|washington post|entertainment weekly|boston globe|chicago tribune|book review|usa today|\bnpr\b|associated press|\bpeople\b|\btime\b magazine|newsweek',
        'awards':r'prize|pulitzer|edgar|national book|book club|\baward|\bbest book',
        'movie':r'film|screen|motion picture|movie|netflix|tv show|television|hollywood|\btv\b|hbo|starz|adapted',
        'recent':r'201[4-8]|20[2-9][0-9]',
        'quotes':r'[!\"]|[\-]{2,}|&quot;|<b>|<strong>',
        'chapt':r'copyright|chapter|all rights|acknowledg|preface|excerpt|foreword|introduction',
        'access':r'twitter|facebook|instagram|www\.|http:|newsletter|email|follow|\.com',
        'review':r'perfect for|fans of|if you|readers of|must.read|unforgettable|couldn.t put|impossible to put|you.ll|page.turner|gripping|\bdebut',
        'fiction':r'thriller|romance|fiction|novel|suspense|crime|detective|mystery',
        'format':r'edition|hardcover|paperback|reissue|published|originally|isbn',
    }
    v = pl.DataFrame({'d':lower}).select([pl.col('d').str.count_matches(r).alias(c) for c, r in patterns.items()])
    for c in v.columns:
        x = v[c].to_numpy().astype('float32')
        add(c, x)
        if c in ['sales', 'movie', 'nyt', 'best', 'press', 'recent', 'awards', 'access']:
            sumx = np.bincount(g, weights=x)[g]
            add(c+'_other', sumx-x)
            add(c+'_rel', (x+.5)/((sumx+1.)/(m.authsize+1)))
    for c, x in [('num', m.cents.values), ('pr', m.price.values), ('pt', np.round(m.price.values).clip(0, 40)), ('title', np.asarray([len(v) for v in title]))]:
        if c in ('pr', 'pt', 'num'):
            pk = pd.factorize(g.astype('float64')*1e5+x.astype('float64'))[0]
            add('same'+c, np.bincount(pk)[pk])
        if c in ('pt', 'title'):
            add('rel'+c, x/(.5+np.bincount(g, weights=x)[g]/np.bincount(g)[g]))
    with open(path, 'wb') as f:
        pickle.dump(out, f, protocol=5)
    return out
