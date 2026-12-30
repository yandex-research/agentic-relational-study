"""Share seasonality estimates between related books, using completed years."""
import numpy as np
from data import WORK, log
from context import reduction
from scipy import sparse as sp


def title_matrix(prod):
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    path = WORK/'titlewords.npz'
    if path.exists():
        return sp.load_npz(path)
    titles = prod['title'].fill_null('').str.replace_all(r'&[a-zA-Z0-9#]+;', ' ')
    cv = CountVectorizer(strip_accents='unicode',
        stop_words=sorted(ENGLISH_STOP_WORDS - {'first', 'one', 'two', 'three', 'last'}), min_df=18, max_df=.1,
        binary=True, dtype=np.float32, ngram_range=(1, 2))
    mt = cv.fit_transform(titles.to_list()).tocsr()
    mt.sort_indices()
    log('title vocabulary', mt.shape)
    sp.save_npz(path, mt, compressed=False)
    return mt


def season_features(aux, t, groups, X):
    sm = reduction(aux)
    p = aux['p']
    d = aux['d']
    age = t - d
    A = age[aux['start']]
    N = aux['cnt']
    n = len(A)
    ok = N > 0
    F = {}
    # Compare each calendar window to a year around it, excluding launch months.
    def moment(offset):
        sigma = np.zeros(n)
        den = np.zeros(n)
        actual = np.zeros(n)
        exp = np.zeros(n)
        for k in range(1, 6):
            end = k*365 - offset
            if end + 200 > t:
                continue
            mature = ok & (A > end + 190)
            obs = sm((age > end - 91) & (age <= end))*mature
            full = sm((age > end - 228) & (age <= end + 137))*mature
            # Dampen very popular items in aggregate estimates.
            w = (1./(4. + full))**.62
            e = (obs @ w)/max((full @ w), .1)*full
            sigma += (obs - e)*w
            den += e*w
            actual += obs
            exp += e
        return sigma, den, actual, exp
    ss, sd, sa, se = moment(0)
    ps, pd_, pa, pe = moment(91)
    F['past_season_cnt'] = sa
    F['past_season_exp'] = se
    F['past_season_ratio'] = (sa + 2)/(se + 2)
    F['past_previous_ratio'] = (pa + 2)/(pe + 2)
    F['past_season_change'] = F['past_season_ratio']/F['past_previous_ratio']
    # Relative trend for older books this year vs prior year and quarter vs year
    m = ok & (A > 820)
    q = sm(age < 91)
    y = sm(age < 365)
    oldy = sm((age >= 365) & (age < 730))
    yt = (y + oldy)*m
    w = 1/(yt + 4)**.65
    e = (y*m @ w)/max(.1, yt @ w)*yt
    yd = e*w
    ys = (y*m - e)*w
    m = ok & (A > 455)
    w = 1/(y + 4)**.65
    e = (q*m @ w)/max(.1, y*m @ w)*(y*m)
    qs = (q*m - e)*w
    qd = e*w
    for k in ['cat', 'genre', 'author']:
        g = groups[k].to_numpy().astype('l')
        def agg(x):
            return np.bincount(g, weights=x)[g] - x
        for name, (u, z) in dict(next=(ss, sd), prev=(ps, pd_), year=(ys, yd), recent=(qs, qd)).items():
            F[f'seas_{k}_{name}'] = agg(u)/(agg(z) + (5 if k == 'author' else 20))
        F[f'seas_{k}_shift'] = (1 + F[f'seas_{k}_next'])/(1 + F[f'seas_{k}_prev'])
    # Borrow strength from neighboring words / bigrams. Normalize against observed global activity.
    def words(name, nu, de, reg=20):
        signal = np.asarray(X.T @ nu.astype('f')).ravel()
        exposure = np.asarray(X.T @ de.astype('f')).ravel()
        w = signal/(exposure + reg)
        nfreq = np.maximum(1, np.diff(X.indptr))
        F['word_'+name] = X @ w/nfreq
        F['word_'+name + '_conf'] = (X @ (w*np.abs(w)))/(.01 + X @ np.abs(w))
        idx = X.indptr[:-1]
        vals = w[X.indices]
        if idx[-1] == len(vals):
            vals = np.r_[vals, 0.]
        F['word_'+name + '_max'] = np.where(np.diff(X.indptr) > 0, np.maximum.reduceat(vals, idx), 0)
        F['word_'+name + '_min'] = np.where(np.diff(X.indptr) > 0, np.minimum.reduceat(vals, idx), 0)
    for key, vals in {'seas':(ss, sd), 'prev':(ps, pd_), 'recent':(qs, qd), 'year':(ys, yd)}.items():
        words(key, *vals)
    F['word_seas_ratio'] = (1 + F['word_seas_conf'])/(1 + F['word_prev_conf'])
    # Trends of the persistent back-list, and activity of new releases for these words
    for key, vec, mask in [('old', A.astype('f'), ok), ('known', ok.astype('f'), np.ones(n, bool)),
       ('popular', np.log1p(q), ok & (A > 365)), ('qactive', q > 0, ok & (A > 365)),
           ('new', np.log1p(q), ok & (A < 180)),
       ('rating', sm(aux['r'])/np.maximum(1, N), ok), ('verified', sm(aux['v'])/np.maximum(1, N), ok)]:
        words(key, (vec - np.mean(vec[mask]))*mask, mask, 40)
    return F
