"""Find anticipation of other titles in the historical reviews."""
from data import DB, CACHE, START
from meta import metadata
from publicity import publicity, titles, products
import polars as pl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import time

def get_mentions():
    path = CACHE/'mentions.pq'
    tic = time.time()
    pub = publicity()
    p = products()
    s = titles(p)
    # Avoid very generic phrases (based on catalog copy), except in a
    # separate count of how common the title is in the catalog.
    ok = (pub['pub_tany']<250)&(pd.Series(s).str.len().to_numpy() >= 8)
    idx, pat = pd.factorize(s[ok])
    keys = np.full(len(p), len(pat), dtype='int32')
    keys[ok] = idx
    if path.exists():
        return keys, pl.read_parquet(path)
    frames = []
    print('titles to look for', len(pat), time.time()-tic, flush=True)
    words = pat.tolist()
    book = pd.Index(pat)
    assert book.is_unique
    # Matching is stateless per review. Process a few chunks concurrently
    # without keeping the full review text in memory.
    from concurrent.futures import ThreadPoolExecutor
    def extract(i, b):
        f = pl.from_arrow(b)
        days = (f['review_time'].dt.date()-START.date()).dt.total_days().cast(pl.Int32).to_numpy()
        pp = f['product_id'].cast(pl.Int32).to_numpy()
        body = f['review_text'].fill_null('').str.to_lowercase().str.replace_all(r'[^a-z0-9]+', ' ')
        hit = (' '+body+' ').str.extract_many(words, overlapping=True)
        v = np.repeat(np.arange(len(f)), hit.list.len().to_numpy())
        tags = book.get_indexer(hit.explode().drop_nulls().to_numpy()).astype('int32')
        keep = keys[pp[v]] != tags
        v = v[keep];tags = tags[keep]
        flag = body.str.contains('wait|soon|release|coming|anticipat|pre order|preorder|looking forward|look forward|next book|already ordered|next in|next one|hope (he|she)').cast(pl.UInt8).to_numpy()
        # one vote per title per review
        df = pl.DataFrame({'row':v, 'tag':tags}).unique(maintain_order=True)
        ix = df['row'].to_numpy()
        print('review mentions', i, round(time.time()-tic, 1), flush=True)
        return pl.DataFrame({'d':days[ix], 'p':pp[ix], 'tag':df['tag'], 'future':flag[ix]})
    pending = []
    reader = pq.ParquetFile(DB/'db/review.parquet')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, b in enumerate(reader.iter_batches(1000000, columns=['review_time', 'product_id', 'review_text'])):
            if len(pending) >= 4:
                frames.append(pending.pop(0).result())
            pending.append(pool.submit(extract, i, b))
        frames.extend(x.result() for x in pending)
    x = pl.concat(frames).sort(['d', 'p', 'tag', 'future'])
    tmp = path.with_suffix('.tmp')
    x.write_parquet(tmp, compression='lz4')
    tmp.replace(path)
    return keys, x

class MentionFeatures:
    def __init__(self):
        self.key, x = get_mentions()
        n = int(self.key.max())+1
        self.n = n
        m, k = metadata()
        aut = k['author']
        dest = aut.astype('int64')*n+self.key
        ia, mp = pd.factorize(dest)
        src = x['p'].to_numpy()
        tag = x['tag'].to_numpy()
        hit = aut[src].astype('int64')*n+tag
        pair = pd.Index(mp).get_indexer(hit)
        self.dp = ia
        self.known = self.key<n-1
        self.ihit = pair.astype('int32')
        self.tag = tag
        self.flag = x['future'].to_numpy()
        self.d = x['d'].to_numpy()
        self.au = aut
        self.src = src
    def features(self, t, pid):
        add = {}
        d = self.d
        n = self.n
        pid = np.asarray(pid)
        ix1 = np.searchsorted(d, t, side='right')
        i0 = np.searchsorted(d, t-365, side='right')
        i1 = np.searchsorted(d, t-91, side='right')
        key = self.key[pid]
        ix = self.dp[pid]
        au = self.au[pid]
        add['ment_ok'] = self.known[pid].astype('float32')
        for left, suffix in [(0, 'all'), (i0, 'yr'), (i1, 'recent')]:
            sl = slice(left, ix1)
            tag = self.tag[sl]
            hit = self.ihit[sl]
            m = hit >= 0
            flag = self.flag[sl]
            def agg(k, x):
                add['ment_'+k+suffix] = x.astype('float32')
            count = np.bincount(tag, minlength=n)[key]
            same = np.bincount(hit[m], minlength=len(self.key))[ix]
            fut = np.bincount(tag, weights=flag, minlength=n)[key]
            fsame = np.bincount(hit[m], weights=flag[m], minlength=len(self.key))[ix]
            agg('n', count)
            agg('ns', same)
            agg('nf', fut)
            agg('nfs', fsame)
            if left>0:
                agg('ind', same/(count+1))
                agg('anticipate', fut/(count+1))
                agg('foc', fsame/(count+1))
                agg('nat', np.bincount(self.au[self.src[sl]], minlength=len(self.key))[au])
        return add
