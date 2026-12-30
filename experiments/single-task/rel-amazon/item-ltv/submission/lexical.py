"""Text/content priors estimated using earlier book launches in the database."""
import numpy as np
import polars as pl
from scipy.sparse import save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from data import CACHE, products
from panel import panel


def matrices():
    """Fixed vocabulary from the untimed product catalog (not the queries)."""
    out = []
    p = products()
    for i, col in enumerate(['title', 'description']):
        path = CACHE/f'tfidf_{i}.npz'
        if not path.exists():
            x = p[col].fillna('').str.lower().str.replace('&amp;', '&', regex=False)
            x = x.str.replace(r'<[^>]+>', ' ', regex=True)
            vec = TfidfVectorizer(strip_accents='unicode', ngram_range=(1, 2-i),
                                   min_df=8 if i == 0 else 35, max_df=.4, dtype=np.float32,
                                   stop_words='english', sublinear_tf=True)
            m = vec.fit_transform(x)
            save_npz(path, m)
        else:
            m = load_npz(path)
        out.append(m)
    return out


def estimate(t, tr, matrices, pid):
    """Learn from items observed as of t. The returned features are used only
    for cold-start titles, which have no events in the fitting sample.
    """
    z = panel(t)
    age, init, peak = z['age'], z['init91'], z['max91']
    assert np.all(age[pid] < 0)
    prev = age >= 40
    # Put earlier launches on a more comparable scale.
    vol = tr.cum.sum(1)
    cur = vol[t] - vol[t-91]
    peakday = (t-z['p91'].astype(int)).clip(min=100, max=t)
    i0 = (t-age.astype(int)+68).clip(min=100, max=t)
    adj = np.clip(cur/(vol[i0]-vol[i0-91]), .65, 4.)**.72
    adj2 = np.clip(cur/(vol[peakday]-vol[peakday-91]), .65, 4.)**.72
    strength = (peak*adj2*.2 + init*adj*.8).astype('float32')
    y = np.log1p(strength)
    w = (.20 + .8*np.exp(-np.maximum(0, age-140)/500))*prev
    prop = np.stack([y, np.maximum(y-2.7, 0), strength>=60, np.log1p(peak),
                     np.log1p(z['c91']), z['vr4096'], z['upop4096']], axis=1).astype('float32')
    out = {}
    for j, x in enumerate(matrices):
        def add(f, v):
            out[f'word_{j}_'+f] = v.astype('float32')
        # Shrink word-level estimates toward the catalog average.
        av = (prop.T@w)/w.sum()
        d = x.T@w
        beta = (x.T@((prop-av)*w[:,None]))/(d[:,None]+5)
        sel = x[pid]
        s = np.asarray(sel.sum(axis=1)).ravel().clip(min=.15)
        fit = (sel@beta)/s[:,None]
        for k in range(fit.shape[1]):
            add('avg'+str(k), fit[:,k])

        def extrema(fn, b):
            v = b[sel.indices]
            res = fn.reduceat(np.r_[v, 0], sel.indptr[:-1])
            res[sel.indptr[:-1] == sel.indptr[1:]] = 0
            return fn(res, 0)
        for k in [0,2,4]:
            add('max'+str(k), extrema(np.maximum, beta[:,k]))
            add('min'+str(k), extrema(np.minimum, beta[:,k]))
        add('known', (sel@np.log1p(d))/s)
        v = x.T@(w*(age<200))
        add('recent_max', extrema(np.maximum, v/(d+2)))
        add('recent', sel@(v/(d+2))/s)
        # Also estimate launch strength jointly from all terms.
        fit = Ridge(2.5 if j == 0 else 1.5, solver='lsqr', tol=.005, max_iter=18)
        fit.fit(x[prev], y[prev], sample_weight=w[prev])
        add('ridge', fit.predict(sel))
    return pl.DataFrame(out)
