"""Relative demand curves of related titles at the same time of year."""
import numpy as np
import polars as pl
from scipy.sparse import load_npz, save_npz
from data import CACHE, products
from meta import metadata
from traffic import Traffic
from features import feat_file


def title_matrix():
    path = CACHE/'title.npz'
    if path.exists():
        return load_npz(path)
    from sklearn.feature_extraction.text import CountVectorizer
    # Title-keyword cohorts: e.g. Christmas, dieting, books for classes.
    p = products()
    text = p.title.fillna('').str.replace('&amp;', '&', regex=False)
    vec = CountVectorizer(strip_accents='unicode', stop_words='english', ngram_range=(1, 2), min_df=20, binary=True, dtype=np.float32)
    out = vec.fit_transform(text).tocsr()
    save_npz(path, out)
    return out


class Seasons:
    def __init__(self, end):
        from data import reviews
        self.tr = Traffic(end)
        self.end = end
        self.meta, self.k = metadata()
        self.sg = self.tr.sg
        self.words = title_matrix()
        x = reviews(end)
        self.pp = x['p'].to_numpy()
        self.dd = x['day'].to_numpy()
        self.n = len(self.meta)
    def counts(self, t, k):
        assert t <= self.end
        a, b = np.searchsorted(self.dd, [t-k+1, t+1])
        return np.bincount(self.pp[a:b], minlength=self.n).astype('float32')
    def seasonal(self, t):
        # For each of the past years, measure this season's behavior relative
        # to a symmetric reference period, for books already then established.
        tr = self.tr;z = {};g = self.sg
        def group(delta, base, tag):
            for k, reg in [('cat', 500), ('sub', 140), ('author', 60)]:
                kx = self.k[k]
                y = np.bincount(kx, weights=delta)
                d = np.bincount(kx, weights=base)
                z[tag+k] = ((y[kx]-delta)/(d[kx]-base+reg)).astype('float32')
            # max and min across title n-grams, shrunken to the market
            x = self.words
            v = (x.T@delta)/(x.T@base+150)
            vs = v[x.indices]
            for fn, k in [(np.maximum, 'hi'), (np.minimum, 'lo')]:
                val = fn.reduceat(np.r_[vs, 0], x.indptr[:-1])
                val[x.indptr[:-1] == x.indptr[1:]] = 0
                z[tag+'words_'+k] = fn(val, 0).astype('float32')
        cnt = np.zeros((4, self.n), np.float32)
        ex = np.zeros_like(cnt)
        for w in range(1, 6):
            u = t-round(365.25*w)
            if u<500:break
            # Compare target and previous quarter to surrounding months, for
            # the same products. Normalize out large platform-level shifts.
            k1 = np.array([u-91, u, u+91, u+182])
            vol = np.stack([tr.avg(j, 91) for j in k1])
            x = np.stack([self.counts(j, 91) for j in k1])
            x *= np.clip((vol.mean(0)/vol)[:, g], .48, 1.85)
            old = ((u-tr.first-220)/225).clip(0, 1)
            a = x.sum(0)
            r = (w**-.45)*old/(1+a/24)
            cnt += x*r
            ex += x*old
        a, b, c, d = cnt
        for k, r, s in [('prev_', b, .5*(b+c)), ('seas_', c, (a*.14+b*.28+c*.35+d*.23))]:
            group(r-s, s, k)
            z[k+'prod'] = (r-s)/(s+1.)
        a, b, c, d = ex
        z['seas_qratio'] = (c+3)/(b+3)
        z['seas_amt'] = a+b+c+d
        z['seas_fraction'] = (c+2)/(z['seas_amt']+8)
        return z

    def generate(self, t, train):
        assert t <= self.end
        ids = pl.read_parquet(feat_file(t, train), columns=['pid'])['pid'].to_numpy()
        z = self.seasonal(t)
        df = pl.DataFrame({c:v[ids] for c, v in z.items()})
        file = season_file(t, train)
        tmp = file.with_suffix('.tmp')
        df.write_parquet(tmp, compression='lz4')
        tmp.replace(file)

def season_file(t, train):
    return CACHE/('season_'+feat_file(t, train).name)
