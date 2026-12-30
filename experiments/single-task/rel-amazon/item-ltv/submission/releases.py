"""Launch priors from a book's publisher, the author's backlist and series."""
import numpy as np
import polars as pl

import html, pickle
from scipy.sparse import csr_matrix
from features import feat_file
from data import CACHE, products
from meta import metadata, groupkeys
from traffic import Traffic
from panel import panel


def author_pairs(g, max_size=270):
    n = len(g)
    p = np.arange(n, dtype='int32')
    size = np.bincount(g)[g]
    size = np.where(size <= max_size, size-1, 0)
    order = g.argsort(kind='stable').astype('int32')
    pos = np.empty_like(p)
    pos[order] = p
    left = np.maximum.accumulate(np.where(np.r_[True, np.diff(g[order]) != 0], p, 0))[pos]
    rp = np.cumsum(size)-size
    ii = np.repeat(p, size)
    jj = (np.arange(len(ii))+left[ii]-rp[ii]).astype('int32')
    jj = order[jj+(jj >= pos[ii])]
    return ii, jj


def links():
    path = CACHE/'links.pkl'
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)
    p = products()
    m, k = metadata()
    n = len(p)
    # Additional author matching, e.g. surname-first spellings
    b = p.brand.map(html.unescape).str.lower().str.replace(r"^visit amazon's (.*) page$", r'\1', regex=True)
    names = b.str.replace(r"\([^)]*\)", '', regex=True).str.findall(r'[a-z0-9]+')
    ak = groupkeys(names.map(lambda a:''.join(sorted(a)) if 2 <= len(a) <= 5 else ''))
    ii, jj = author_pairs(k['author'])
    i2, j2 = author_pairs(ak, 90)
    keep = k['author'][i2] != k['author'][j2]
    ii = np.r_[ii, i2[keep]]
    jj = np.r_[jj, j2[keep]]
    # Bigram/unigram overlap with other titles by this author. Ignore generic
    # series identifiers such as "Volume 2" for matching.
    ignore = set('the of on a an in and i by that book part trilogy volume vol novel series edition my to for no new unabridged from print audio paperback large'.split())
    title = p.title.str.lower().map(html.unescape)
    words = title.str.findall(r'[a-z]+').map(lambda w:set(w)-ignore)
    keys = sorted(set().union(*words))
    mp = {x:i for i, x in enumerate(keys)}
    doclen = words.str.len().to_numpy()
    nt = np.cumsum(np.r_[0, doclen])
    col = np.fromiter((mp[w] for s in words for w in sorted(s)), dtype=np.int32)
    idf = np.log(n/(1.+np.bincount(col))).astype('float32')
    x = csr_matrix((idf[col]**.5, col, nt), shape=(n, len(mp)))
    denom = np.asarray(x.multiply(x).sum(axis=1)).ravel()+.5
    sim = np.empty(len(ii), 'float32')
    for i in range(0, len(ii), 500000):
        sl = slice(i, i+500000)
        a = ii[sl]
        c = jj[sl]
        sim[sl] = np.asarray(x[a].multiply(x[c]).sum(axis=1)).ravel()/np.sqrt(denom[a]*denom[c])
    coll = (k['cat'][ii] == k['cat'][jj])
    series = (k['series'][ii] == k['series'][jj])
    closeness = .7*sim+.2*series+.1*coll
    jj = np.ascontiguousarray(jj)
    ii = np.ascontiguousarray(ii)
    # Number of references in other titles in the static catalog. How many
    # series entries seem to exist? Is there another edition of the same book?
    raw = title.str.replace('[^a-z0-9]+', '', regex=True)
    d = {}
    def add(f, v):
        d[f] = np.asarray(v, 'float32')
    def sm(x):
        return np.bincount(ii, weights=x, minlength=n)
    def mx(x):
        v = np.zeros(n, 'float32')
        np.maximum.at(v, ii, x)
        return v
    marketing = (m.d_top+m.d_press*.3+m.d_times+m.d_award*.3).to_numpy()
    add('sim_max', mx(sim))
    add('sim_num', sm(sim>.2))
    add('sim_strong', sm(sim>.65))
    add('sim_cat', sm(coll))
    add('sim_same', sm(k['same'][ii] == k['same'][jj]))
    add('sim_size', sm(None))
    add('sim_close', sm(np.abs(ii-jj)<500))
    add('sim_score', np.log1p(denom))
    add('sim_market', mx(marketing[jj]))
    add('sim_marketing', sm(marketing[jj])/(d['sim_size']+.5))
    add('sim_pages', sm(m.page.to_numpy()[jj])/(d['sim_size']+.5))
    add('sim_meanprice', sm(m.price.to_numpy().clip(2, 38)[jj])/(d['sim_size']+.5))
    add('sim_exact', raw.groupby(raw).transform('size'))
    add('sim_different', p.description.groupby(p.description).transform('size').fillna(0))
    add('sim_local', mx(sim*(np.abs(ii-jj)<3000)))
    add('sim_price', m.price/(1+d['sim_meanprice']))
    # Format and marketing language. Some editions carry the audience of
    # a whole work; others are special translations or collector editions.
    for key, v in {
        'collector':'library binding|turtleback|thorndike|wheeler|large print|mass market|paperback|signed|audiobook|audio|\\bcd\\b|unabridged|prebound|reader.s digest',
        'intl':'spanish|italian|french|german|polish|chinese|korean|japanese|swedish|\\bde\\b|dutch|portuguese|hindi|russian|translation|language|\\bel\\b|\\bla\\b',
        'short':r'novella|stories|anthology|short story|prequel|sampler|bonus|collection|companion|bundle|boxed|special edition|reprint|anniversary|omnibus',
        'commercial':'thriller|novel|mystery|romance|murder|detective|suspense|crime|saga',
        'reissue':r'volumes|edition|illustrated|paperback|hardcover|classic|unofficial|summary|notes|analysis|guide to|hardback',
        'school':'grade|school|learning|reader|curriculum|test|teacher|reading|english|beginner',
        'tag':r'[:(\[]'}.items():
            add('sm_'+key, title.str.contains(v))
    add('sm_main', title.str.split('[:(]', regex=True).str[0].str.count(r'\w+'))
    add('sm_price', np.isin(np.rint(p.price*100).astype(int).values%100, [99, 49, 95, 0, 50, 98, 25, 75]))
    # Characterize marketing on the imprint, not just this individual title.
    for col in ['price_n', 'd_best', 'd_times', 'd_press', 'romance', 't_novel', 'p99', 'priced', 'authsize']:
        val = m[col].clip(0, 30)
        add('im_'+col, val.rolling(71, center=True, min_periods=1).mean())
    obj = (d, ii, jj, sim, closeness)
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=5)
    return obj


class Launch:
    def __init__(self, end):
        self.tr = Traffic(end)
        self.meta, self.k = metadata()
        self.nd, self.ii, self.jj, self.sim, self.close = links()
        self.n = len(self.meta)
    def data(self, t, pid):
        assert t <= self.tr.end
        p = self.meta
        h = panel(t)
        tr = self.tr
        ii, jj = self.ii, self.jj
        n = len(pid)
        out = {k:a[pid] for k, a in self.nd.items()}
        pos = np.full(self.n, -1, np.int32)
        pos[pid] = np.arange(n)
        keep = pos[ii] >= 0
        ii = ii[keep]
        jj = jj[keep]
        idx = pos[ii]
        def sm(x):
            return np.bincount(idx, weights=x, minlength=n).astype('float32')
        def mx(x):
            v = np.zeros(n, 'float32')
            np.maximum.at(v, idx, x)
            return v
        def add(f, x):
            out[f] = np.asarray(x, 'float32')
        def norm(v, den=1.):
            return v/np.maximum(np.asarray(den, 'float32'), 1.)
        # Estimate release performance in current-market units.
        vol = tr.cum.sum(1)
        cur = vol[t]-vol[t-91]
        age = h['age']
        active = age >= 0
        peak = h['max91']
        rdate = (t-h['p91'].astype(int)).clip(min=100, max=t)
        ix = (t-age.astype(int)+68).clip(min=100, max=t)
        mult = np.clip(cur/(vol[rdate]-vol[rdate-91]), .65, 4.)**.72
        adj = np.clip(cur/(vol[ix]-vol[ix-91]), .65, 4.)**.72
        launch = peak*mult
        init = h['init91']*adj
        strength = (launch*.45+init*.55)
        recently = active&(age<820)
        # Evidence it was a genuine release and not a reprint/backlist item.
        main = active&(h['max7'] >= 3)&(h['init91'] >= np.minimum(8, .15*peak))
        # Publisher/imprint statistics of release profiles
        for w in [12, 95]:
            left = (pid-w).clip(min=0)
            right = (pid+w+1).clip(max=self.n)
            def tot(x):
                c = np.cumsum(np.r_[0, x], dtype=float)
                return c[right]-c[left]-x[pid]
            prior = tot(recently)
            nr = tot(active)
            for k, x in [('huge', peak >= 150), ('major', peak >= 40), ('main', main), ('reprint', h['init91']<3), ('initial', np.log1p(init)), ('adjpeak', np.log1p(launch)), ('old', age>1100)]:
                add('imp'+str(w)+k, norm(tot(active*x), nr))
                if k not in ['old', 'adjpeak']:
                    add('rec'+str(w)+k, norm(tot(recently*x), prior))
            add('imp%dnb'%w, tot(active&(age <= 91)))
            add('imp%dnr'%w, prior)
        # Weighted author priors: combine evidence of similar titles, age,
        # recent launches, format, and whether it's the same catalog range.
        sim = self.sim[keep]
        close = self.close[keep]
        a = age[jj]
        valid = active[jj]
        strong = main[jj]
        v = strength[jj]
        logv = np.log1p(v)
        add('pr_n', sm(valid))
        add('pr_best', mx(v))
        add('pr_main', sm(strong))
        add('pr_near', sm(valid&(np.abs(ii-jj)<2000)))
        add('pr_near_max', mx(v*(np.abs(ii-jj)<2000)))
        add('pr_bestmain', mx(v*strong))
        add('pr_same', sm((sim>.2)&valid))
        add('pr_samemax', mx(v*(sim>.2)))
        add('pr_unseen', sm(~valid))
        add('pr_more', sm((~valid)&(sim>.2)))
        add('pr_moresame', sm((~valid)&(sim>.7)))
        add('pr_nbig', sm((peak[jj] >= 100)&(a <= 1000)))
        add('pr_maj', sm(strong&(a <= 1000)))
        add('pr_rel', mx(close*valid))
        add('pr_relun', mx(close*(~valid)))
        for f, condition in [('high', peak[jj] >= 50), ('rel', sim>.2), ('main', strong)]:
            y = t-mx((t-a)*condition*valid)
            add('pr_last'+f, np.where(y == t, -1, y))
        time_w = np.exp(-np.maximum(45, a)/375)*np.minimum(.95, .50+(a+1)*.01)
        dat_w = np.exp(-np.maximum(50, a)/660)
        same_cat = self.k['cat'][ii] == self.k['cat'][jj]
        same_imp = np.abs(ii-jj) <= 1500
        sim_w = np.exp(np.minimum(close, .62)*6 - 1.8*(sim>.87))
        price = p.price.to_numpy()
        pr = np.exp(-np.abs(np.log((price[ii]+.5)/(price[jj]+.5)))*2)
        match = sim_w*(.3+.7*same_cat)*(.25+.75*same_imp)*(.35+pr)
        big = (1+v.clip(0, 200))**.35
        for prefix, w in [('time', time_w), ('sim', sim_w*dat_w), ('title', match*dat_w), ('hit', time_w*big), ('main', dat_w*strong)]:
            w = w*valid
            ws = sm(w)
            den = np.maximum(.00001, ws)
            def avg(x):
                return sm(w*x)/den
            def feat(k, x):
                add('pr_'+prefix+k, x)
            feat('mass', ws)
            feat('log', avg(logv))
            feat('pow', avg(np.sqrt(v))**2)
            feat('mean', avg(v))
            feat('boost', avg(v*v)/(1+avg(v)))
            feat('q1', avg(h['c91'][jj]))
            feat('count', avg(h['cnt'][jj]))
            if prefix in ['hit', 'title']:
                for name in ['init7', 'init91', 'max7', 'max91', 'c365', 'vr4096', 'rt4096', 'sameauth4096', 'upop4096', 'free4096']:
                    feat(name, avg(h[name][jj]))
        # Best recent launch on the backlist, and trend vs other titles
        hit = mx(v*np.exp(-a/1060))
        add('pr_peak', hit)
        add('pr_act', sm(h['c91'][jj]))
        add('pr_power', (out['pr_hitpow']+.1)/(out['pr_timepow']+1))
        add('pr_focus', (out['pr_titlepow']+.1)/(out['pr_timepow']+1))
        add('pr_skew', out['pr_act']/(1+hit))
        add('pr_freq', (out['pr_nbig']+1)/(out['pr_n']+2))
        return out
    def generate(self, t, train):
        tab = pl.read_parquet(feat_file(t, train), columns=['pid', 'age'])
        ids = tab['pid'].to_numpy()
        idx = tab['age'].to_numpy() <= 365
        vals = self.data(t, ids[idx])
        vals['pid'] = ids[idx]
        file = launch_file(t, train)
        tmp = file.with_suffix('.tmp')
        pl.DataFrame(vals).write_parquet(tmp, compression='lz4')
        tmp.replace(file)

def launch_file(t, train):
    return CACHE/('launch_'+feat_file(t, train).name)
