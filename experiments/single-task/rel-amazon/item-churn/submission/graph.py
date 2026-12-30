import numpy as np
from pathlib import Path
from data import WORK
from context import reduction
import ctypes
import subprocess


def graph_features(aux, t, un, groups):
    p, u, d, r, v = (aux[x] for x in ('p', 'u', 'd', 'r', 'v'))
    sm = reduction(aux)
    age = t - d
    N = aux['cnt']
    n = len(N)
    ptr = np.r_[0, aux['end']].astype('i')
    A = age[aux['start']]
    R = age[aux['end'] - 1]
    q = sm(age < 91)
    y = sm(age < 365)
    e = sm(np.exp(-np.arange(t + 1)/200).astype('f')[age])
    past = sm((age >= 91) & (age < 456))
    old = age + 120 <= A[p]
    season = sm((((age - 1)%365) >= 274) & old & (age < 1460))
    vec = dict(pop=np.log1p(N), logage=np.log1p(A), rec=np.log1p(R), rat=sm(r)/np.maximum(N, 1),
        v=sm(v)/np.maximum(N, 1),
             q=np.log1p(q), yr=np.log1p(y), growth=(q + 1)/(y + 4), act=(q > 0), e=np.log1p(e),
             old=(A > 730), new=(A < 180), young=(y + .5)/(N + 1), res=np.log((q + 1)/(past*.25 + 1)),
             season=(season + 2)/(sm(old & (age < 1460)) + 8))
    names = ['same', 'earlier', 'later', 'simul', 'nAuthor', 'ar', 'cat', 'old', 'new', 'veryold', 'y',
        'q', 'after', 'week', 'pop', 'age', 'verified']
    names = [f'reader_{k}_{s}' for s in ['all', '91'] for k in names]
    names += ['coproducts_'+k for k in ['n', 'degree', 'co', 'mass', 'strong', 'high', 'sim',
        'maxfrac', 'cover', 'maxsim', 'maxco', 'maxmass', 'repeated', 'maxnonauth', 'strongfrac']]
    names += [f'co_{s}_{k}' for s in ['prior', 'mass', 'closest', 'author'] for k in vec]
    mat = np.column_stack(list(vec.values())).astype('f')
    out = np.zeros((n, len(names)), 'f')
    assert mat.shape[1] == 15 and len(names) == 109
    libpath = WORK/'graph.so'
    src = Path(__file__).with_suffix('.cpp')
    if not libpath.exists() or src.stat().st_mtime > libpath.stat().st_mtime:
        subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-fPIC', '-shared',
            '-fopenmp', str(src), '-o', str(libpath)], check=True)
    lib = ctypes.CDLL(str(libpath))
    fn = lib.graph
    fn.restype = None
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*9
    arr = [np.ascontiguousarray(x) for x in (ptr, p, u, d, v, groups['author'].to_numpy(),
        groups['cat'].to_numpy(), mat, out)]
    assert all(x.dtype.itemsize == 4 for x in arr)
    fn(n, un, len(p), t, *[x.ctypes.data for x in arr])
    return dict(zip(names, out.T))
