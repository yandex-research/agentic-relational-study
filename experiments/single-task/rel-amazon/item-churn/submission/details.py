"""Pricing, editions, reviewer segment, and launch signatures."""
import numpy as np
import polars as pl
from data import DB
from context import reduction
from catalogue import moving_sum


def detailed_static(prod, groups):
    p = pl.col('price')
    d = pl.col('description').fill_null('')
    b = pl.col('brand')
    a = pl.col('title')
    cent = (p*100).round(0).cast(pl.Int32)%100
    # Product-market / catalogue indicators
    cat = pl.col('category').list.get(1, null_on_oob=True).fill_null('').str.replace_all('&amp;', '&', literal=True)
    sernum = a.str.to_lowercase().str.extract(r'(?:book|volume|vol\.|#|part)\s*([0-9]{1,3})', 1).cast(pl.Int32)
    sty = prod.select(
       d.str.contains(r'(?i)editorial|kirkus|booklist|publisher|school library journal|weekly|library journal').alias('publisher'),
       d.str.contains(r'(?i)author|writes| lives | born |graduated|university').alias('bio'),
       d.str.contains(r'(?i)http|www\.|amazon|[.]com|@|facebook|twitter').alias('media'),
       d.str.contains(r'(?i)new york times|bestseller|bestselling|best-selling|best seller|award-winning|award winning').alias('nyt'),
       d.str.contains(r'(?i)praise|reviews|press|raved|critics|reader|recommend').alias('praise'),
       d.str.contains(r'(?i)thank you|purchase|condition|shipping|return|satisfaction').alias('deals'),
       d.str.count_matches('&#|&[a-z]+;').alias('desc_code'), d.str.count_matches('<br|<i>|<b>').alias('desc_br'),
       pl.col('description').is_null().alias('desc_missing'),
       b.str.count_matches('\\.|,|&|;').alias('b_etc'), b.str.count_matches('[A-Z]').alias('b_caps'),
       a.str.count_matches(r'\b[A-Z]+\b').alias('titlecaps'), a.str.count_matches(r'[ \-:]').alias('titlewords'),
       a.str.count_matches(r'\(').alias('parens'), a.str.count_matches('[^a-zA-Z0-9 ]').alias('symbol'),
       a.str.contains(r'(?i)spanish|english edition|espa.ol|italian|french|german|bilingual|japanese').alias('foreign'),
       a.str.contains(r'(?i)boxed|holiday|valentine|christmas|santa|winter|halloween|easter|thanksgiving|calendar|advent|summer').alias('seasonal'),
       a.str.contains(r'(?i)christmas|santa|advent').alias('december'),
       a.str.contains(r'(?i)cook|diet|coloring|exercise|weight loss|fitness|nutrition|resolution|daily|devotional').alias('newyear'),
       sernum.alias('volnum'), (sernum == 1).alias('firstvolume'),
       cat.str.contains('Fiction|Mystery|Romance|Teen|Graphic|Lesbian').alias('fiction'),
       cat.str.contains('Children').alias('children'),
           cat.str.contains('Bibles|Religion').alias('religion'), cat.str.contains('Romance').alias('romance'),
       cat.str.contains('Health|Self-Help|Cookbooks|Sports').alias('health'),
           cat.str.contains('Mystery').alias('mystery'),
       cat.str.contains('Education|Medical|Textbook|Reference|Technology|Test Prep|Math|Engineering').alias('reference'),
       (cent == 99).alias('p99'), (cent == 95).alias('p95'), (cent == 0).alias('pwhole'),
       (p*100).round(0).cast(pl.Int32).mod(500).alias('p500'))
    price = prod['price'].to_numpy()
    pr = np.log(price + .1)
    rounded = np.isin(np.rint(price*100)%100, [0, 50, 95, 99])
    F = {}
    for key in ['book', 'series', 'author', 'genre']:
        g = groups[key].to_numpy()
        def agg(x):
            return np.bincount(g, weights=x)[g] - x
        ct = agg(np.ones(len(g)))
        norm = np.maximum(1, ct)
        avg = agg(pr)/norm
        lo = np.full(g.max() + 1, 1e5)
        np.minimum.at(lo, g, price)
        F[key + 'pavg'] = avg
        F[key + 'pstd'] = np.sqrt(np.maximum(0, agg(pr**2)/norm - avg**2))
        F[key + 'pratio'] = pr - avg
        F[key + 'pmin'] = lo[g]
        F[key + 'prel'] = price/(.1 + lo[g])
        F[key + 'prnd'] = agg(rounded)/norm
    for w in [10, 100]:
        avg = (moving_sum(pr, w) - pr)/(2*w)
        F['price_ratio'+str(w)] = pr - avg
        F['price_rnd'+str(w)] = (moving_sum(rounded, w) - rounded)/(2*w)
        F['price_mean'+str(w)] = avg
        F['price_similar'+str(w)] = sum((price == np.roll(price, j)).astype('f') for j in range(-w, w + 1) if j)
    return sty.hstack(pl.DataFrame(F)).cast(pl.Float32).fill_null(-1)


def user_segments():
    c = pl.read_parquet(DB/'customer.parquet').sort('customer_id')
    x = pl.col('customer_name').fill_null('')
    c = c.select((x == 'Amazon Customer').alias('amazon'), (x == 'Kindle Customer').alias('kindleusr'),
             x.str.contains('(?i)read|book|review|literary|blog|author|write|romance|kindle|story').alias('reader'),
             x.str.contains(r'(?i)\d|_|[.](?:com|net|org)').alias('special'),
             x.str.contains(' ').alias('space'), pl.len().over('customer_name').log().alias('freq'),
             x.str.len_chars().clip(0, 40).alias('size')).cast(pl.Float32)
    return {col:c[col].to_numpy() for col in c.columns}


def market_features(aux, t, groups, segments):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    N = aux['cnt']
    n = len(N)
    A = age[aux['start']]
    R = age[aux['end'] - 1]
    ok = N > 0
    F = {}
    q = sm(age < 91)
    y = sm(age < 365)
    for k, signal in segments.items():
        x = signal[u]
        F['name_'+k] = sm(x)/np.maximum(N, 1)
        F['name_recent'+k] = sm((age < 91)*x)/np.maximum(q, 1)
    F['pubday'] = (t - A + 1)%7 # 0 Monday
    F['lastdow'] = (t - R + 1)%7
    F['tuesday'] = sm((d + 1)%7 == 1)/np.maximum(N, 1)
    F['weekend'] = sm((d + 1)%7 > 4)/np.maximum(N, 1)
    F['gap_lower_bound'] = np.maximum(5 - N, 0)
    F['at_minimum'] = N == 5
    F['age_censored'] = t - A
    # Prior for titles which entered this book cohort before the time coverage of the database
    for w in [24, 128]:
        cross = np.where((A > t - 730) & ok, 1., 0.)
        pc = 1 - (moving_sum(cross, w) - cross)/(moving_sum(ok, w) - ok + 2)
        F[f'newborn_{w}'] = pc*np.maximum(5 - N, 0)
    # assess whether it is still an advance-review campaign or an organic launch
    vert = v > 0
    natural = (aux['arc'] == 0) & (aux['free'] == 0)
    organic = vert & natural
    early = age >= (A[p] - 28)
    for k, mask in [('regular', organic), ('confirmed', vert), ('promoted', ~natural),
        ('casual', vert & (aux['loglen'] < 4.6)), ('unverified', ~vert)]:
        cnt = sm(mask)
        F[k + '_total'] = cnt
        a1 = np.maximum.reduceat(np.where(mask, age, -1), aux['start'])
        a0 = np.minimum.reduceat(np.where(mask, age, 4000), aux['start'])
        F[k + '_gap'] = A - a1
        F[k + '_launchage'] = a1
        F[k + '_recency'] = a0
        F[k + '_span'] = np.maximum(0, a1 - a0)
        F[k + '_since'] = (cnt + .5)/(np.maximum(0, a1) + 40)
        F[k + '_launch'] = sm(mask & early)/np.maximum(sm(early), 1)
        F[k + '_post'] = post = sm(mask & ~early)
        F[k + '_rate30'] = (post + .5)/(np.maximum(0, A - 28) + 60)
        F[k + '_mean'] = sm(age*mask)/np.maximum(cnt, 1)
        F[k + '_early'] = sm(mask & (age >= a1[p] - 14))
        F[k + '_log'] = sm(np.log(age + 1)*mask)/np.maximum(cnt, 1)
        for w in [90, 360]:
            ew = np.exp(-np.arange(t + 1)/w).astype('f')[age]
            a = np.exp(-np.maximum(0, a1)/w)
            c = sm(ew*mask)
            F[k + f'_ew{w}'] = c
            F[k + f'_ewrate{w}'] = (c + .3)/((1 - a)*w + 30)
    # date of last new launch for each author, and numbers of other active titles by relative publication age
    g = groups['author'].to_numpy().astype('l')
    def agg(x):
        return np.bincount(g, weights=x)[g] - x
    newest = np.full(g.max() + 1, t + 1)
    np.minimum.at(newest, g, np.where(ok, A, t + 1))
    same = ((A == newest[g]) & ok)
    nextnew = np.full_like(newest, t + 1)
    np.minimum.at(nextnew, g, np.where(ok & ~same, A, t + 1))
    fage = np.where(same & (agg(same) == 0), nextnew[g], newest[g])
    F['brand_newest'] = fage
    F['brand_before'] = A - fage
    F['brand_is_latest'] = same
    F['brand_oldest_proxy'] = agg((A > t - 500) & ok)
    for w in [14, 45, 91, 182]:
        launched = (A < w) & ok
        count = sm(age < w)
        F[f'author_old_{w}'] = agg(count*~launched)
        F[f'author_new_{w}'] = agg(count*launched)
        F[f'author_count_{w}'] = agg(count > 0)
        F[f'author_other_{w}'] = agg(count)
        F[f'author_v_{w}'] = agg(sm(v*(age < w)))
        F[f'author_rate_{w}'] = (agg(count) + .5)/(agg(y) + 2)
    return F
