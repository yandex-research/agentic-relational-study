"""Prefix-only per-book, catalog neighborhood and author features. The C++
helper computes histories over the sorted arrays passed by Events."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import numpy as np
import ctypes as ct
import subprocess, time
import polars as pl

from data import CACHE, reviews, TEST, TX_FLAGS


def stats_lib():
    from pathlib import Path
    source = Path(__file__).with_name('stats.cpp')
    so = CACHE/'stats.so'
    if not so.exists() or so.stat().st_mtime<source.stat().st_mtime:
        subprocess.run(['g++', '-std=c++17', '-O3', '-ffast-math', '-fPIC', '-shared', '-fopenmp', str(source), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    return lib

def ptr(x):
    return ct.c_void_p(x.ctypes.data)

class Events:
    def __init__(self, k, end=TEST):
        tic = time.time()
        self.lib = stats_lib()
        self.np = len(k['author'])
        self.end = end
        x = reviews(end)
        n = len(x)
        self.pp = x['p'].to_numpy()
        self.dd = x['day'].to_numpy()
        pos = np.arange(n)
        u = x['u'].to_numpy()
        nu = int(u.max())+1
        # Number of previous reviews by this customer of books by the author.
        pair = k['author'][self.pp].astype('int64')*nu+u
        ix = pair.argsort(kind='stable')
        same = pair[ix]
        start = np.r_[True, same[1:] != same[:-1]]
        sameauth = np.empty(n, 'int32')
        sameauth[ix] = pos-np.maximum.accumulate(start*pos)
        del pair, same, start, ix
        col = ['day', 'u', 'rating', 'verified', 'len', 'slen', 'star', *TX_FLAGS]
        assert len(col) == 23
        data = np.ascontiguousarray(x.select(col).to_numpy(), dtype=np.int32)
        extra = np.empty((n, 10), np.float32)
        self.lib.enrich(n, self.np, nu, ptr(self.pp), ptr(sameauth), ptr(data), ptr(extra))
        ip = np.argsort(self.pp, kind='stable')
        self.idx = ip
        self.data = data[ip]
        self.extra = extra[ip]
        self.offset = np.cumsum(np.r_[0, np.bincount(self.pp, minlength=self.np)], dtype=np.int32)
        header = ct.create_string_buffer(1_000_000)
        nc = self.lib.fill(0, 0, None, None, None, None, 0, header)
        self.cols = header.value.decode().split()
        assert len(set(self.cols)) == nc
        print('Events indexed.', n, len(self.cols), 'features', round(time.time()-tic, 1), 'sec', flush=True)
    def counts(self, start, end):
        assert end <= self.end
        a, b = np.searchsorted(self.dd, [start+1, end+1])
        return np.bincount(self.pp[a:b], minlength=self.np)
    def summary(self, t):
        assert t <= self.end
        out = np.empty((self.np, len(self.cols)), np.float32)
        self.lib.fill(t, self.np, ptr(self.offset), ptr(self.data), ptr(self.extra), ptr(out), out.shape[1], None)
        return dict(zip(self.cols, out.T))


def author_features(t, z, meta, k):
    """Catalog depth, friends' popularity and launch profiles besides this book."""
    feats = {}
    age = z['age']
    cnt = z['cnt']
    active = (age >= 0).astype(np.float32)
    for key in ['author', 'series', 'same']:
        g = k[key];ng = int(g.max()+1)
        def add(f, x):
            feats[key+'_'+f] = np.asarray(x, 'float32')
        def tot(x):
            return np.bincount(g, weights=x, minlength=ng)[g]-x
        def mx(x):
            v = np.zeros(ng, 'float32')
            np.maximum.at(v, g, x)
            y = v[g]
            # exclude the item, falling back to second-highest (ties allowed)
            sel = (x >= y)&(y>0)
            unique = (np.bincount(g[sel], minlength=ng) == 1)
            idx = sel & unique[g]
            b = np.zeros_like(v)
            np.maximum.at(b, g, np.where(idx, 0, x))
            y[idx] = b[g[idx]]
            return y
        num = tot(active)
        add('n', num)
        for f in ['cnt', 'c91', 'c365', 'c28', 'init91', 'max91']:
            add(f, tot(z[f]))
        add('active', tot(1.*(z['c91']>0)))
        if key == 'same':continue
        for f in ['cnt', 'max91', 'init91', 'c91', 'max7']:
            add('max'+f, mx(z[f]))
        add('mean', tot(cnt)/np.maximum(1, num))
        add('med', tot(np.log1p(cnt))/np.maximum(1, num))
        add('first', mx(age))
        add('latest', t-mx(np.where(age >= 0, t-age, 0)))
        add('yr', tot(active*(age<365)))
        if key == 'series':continue
        nact = tot(1.*(z['c365']>0))
        rc = tot(z['c91'])
        p = tot(z['q1'])
        rl = tot(z['c28'])
        add('trend', (rc+5)/(p+5))
        add('trend28', (rl+3)/(rc+9))
        add('avn', rc/np.maximum(1, nact))
        add('n_yr', nact)
        add('rn1', tot(1.*(z['c91']>9)))
        add('big', tot(1.*(cnt>100)))
        add('rnt', tot(1.*(z['c28']>0)))
        add('rnv', tot(z['v91']))
        add('rnv28', tot(z['v28']))
        add('r7', tot(z['c7']))
        add('r28max', mx(z['c28']))
        add('ryrmax', mx(z['c365']))
        add('avpr', tot(meta.price.to_numpy().clip(0, 50))/np.maximum(1, meta.authsize.to_numpy()-1))
        add('samecat', np.bincount(g, weights=meta.fiction)[g]-meta.fiction.to_numpy())
        for f in ['vr4096', 'rt4096', 'upop4096', 'arc4096', 'sameauth4096']:
            add(f, tot(cnt*z[f])/np.maximum(tot(cnt), 1))
        for period in [91, 365, 820]:
            m = active*(age<period)
            n1 = tot(m)
            add('n'+str(period), n1)
            for f in ['max91', 'max7', 'init91', 'init30']:
                vals = z[f]*m
                add(f+'avg'+str(period), tot(vals)/np.maximum(n1, 1))
                if f in ['max91', 'init91']:
                    add(f+'max'+str(period), mx(vals))
        # Two most recent older titles, excluding the subject title.
        which = np.arange(len(g))
        orig = np.where(age >= 0, t+1-age, 0.)
        for f, keyscore in [('last', orig), ('best', z['c365'])]:
            # tie-break deterministically
            s = keyscore.astype(np.int64)*(len(g)+1)+which
            s[keyscore <= 0] = -1
            first = np.full(ng, -1, 'int64')
            np.maximum.at(first, g, s)
            y = first[g];high = (s == y)
            snd = np.full_like(first, -1)
            np.maximum.at(snd, g, np.where(high, -1, s))
            y[high] = snd[g[high]]
            valid = y >= 0
            idx = np.maximum(0, y%(len(g)+1)).clip(max=len(g)-1)
            for u in ['age', 'max7', 'max91', 'init30', 'init91', 'c91', 'cnt', 'c365']:
                add(f+u, z[u][idx]*valid)
    return feats


def imprint_features(z):
    # Nearby ISBN ranges tend to contain titles from the same press.
    a = z['age']
    valid = (a >= 0).astype(float)
    recent = valid*(a<730)
    d = {}
    pos = np.arange(len(a))
    for w in [9, 64]:
        left = (pos-w).clip(min=0)
        right = (pos+w+1).clip(max=len(pos))
        def tot(v):
            c = np.cumsum(np.r_[0, v], dtype=float)
            return c[right]-c[left]-v
        nn = tot(valid)
        nr = tot(recent)
        safe = np.maximum(nn, 1)
        def add(f, x):
            d['loc'+str(w)+f] = x.astype('float32')
        add('size', nn)
        add('age', tot(a*valid)/safe)
        add('new', nr)
        add('rate', nr/safe)
        add('log', tot(np.log1p(z['cnt']))/safe)
        add('big', tot(1.*(z['cnt']>100))/safe)
        add('d91', tot(np.log1p(z['c91']))/safe)
        add('init', tot(np.log1p(z['init91'])*recent)/np.maximum(nr, 1))
        add('max', tot(np.log1p(z['max91']))/safe)
    return d

def ratios(z):
    f = {};q = z['q0'];a = z['age']
    for u, v in [(3, 14), (7, 28), (14, 56), (28, 91), (7, 91), (91, 182), (91, 365), (28, 365)]:
        x = z[f'c{u}']
        n = z[f'c{v}']
        name = f'{u}v{v}'
        f['rate'+name] = (x+.5)/(n+1.)
        f['delta'+name] = (x-n*u/v)/(n+1.)**.5
    f['frac91'] = (q+.5)/(z['cnt']+1)
    f['frac365'] = (z['c365']+.5)/(z['cnt']+1)
    f['maxfrac'] = (q+.5)/(z['max91']+1)
    f['maxfrac28'] = (z['c28']+.5)/(z['max28']+1)
    f['base'] = (.5*q+.24*z['q1']+.15*z['q2']+.11*z['q3'])
    f['rate4'] = (z['c365']+1.)/np.maximum(15, np.minimum(a+1, 365))*91
    f['rec_rate'] = z['r1']*(z['e90']+1)/90
    f['burst'] = (z['max7r']+0.1)/(q+.5)
    f['pseudoage'] = np.minimum(a, z['qt5']*1.12)
    f['density'] = (q+1.)/np.maximum(1, z['days91'])
    f['density28'] = (z['c28']+1.)/np.maximum(1, z['days28'])
    return f


def build(t, events, meta, k, train=True, verbose=False):
    tic = time.time()
    z = events.summary(t)
    from panel import save
    save(t, z)
    if verbose:
        print('summary', time.time()-tic, flush=True)
    d = ratios(z)
    d.update(author_features(t, z, meta, k))
    d.update(imprint_features(z))
    if verbose:
        print('other', time.time()-tic, flush=True)
    y = events.counts(t, t+91) if train else np.full(events.np, -1)
    ids = np.flatnonzero(y) if train else np.arange(events.np)
    assert len(set(z)&set(d)) == len(set(z)&set(meta)) == len(set(d)&set(meta)) == 0
    feats = {c:a[ids].astype(np.float32, copy=False) for c, a in {**z, **d}.items()}
    if verbose:
        print('take', time.time()-tic, flush=True)
    df = pl.DataFrame({'pid':ids.astype(np.int32), 't':np.int32(t), 'y':y[ids].astype(np.float32), **feats})
    return df

def feat_file(t, train=True):
    return CACHE/(('train' if train else 'catalog')+'_'+str(t)+'.pq')
