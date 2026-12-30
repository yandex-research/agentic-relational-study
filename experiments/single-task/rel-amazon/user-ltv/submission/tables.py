"""Rolling learning tables. Features only use edges dated through D (inclusive)."""
import ctypes
import datetime
from pathlib import Path
import subprocess
import time

import numpy as np

from preprocess import day, VAL

HERE = Path(__file__).resolve().parent
COLUMNS = (HERE / 'features.txt').read_text().splitlines()
DAY = datetime.timedelta(days=1)


def training_dates(cutoff):
    # Quarterly grid anchored on the supplied tables, plus three offsets. Even
    # the newest label ends on or before `cutoff`. All points have the same
    # query eligibility rule and the same forecast horizon.
    start = datetime.date(2013, 1, 1)
    dates = [VAL - (91 * j + offset) * DAY
             for j in range(12) for offset in (0, 23, 46, 68)]
    return sorted(d for d in dates if start <= d and d + 91 * DAY <= cutoff)


class Database:
    def __init__(self, path):
        path = self.path = Path(path)
        self.asof = datetime.date.fromisoformat((path/'asof').read_text())
        # Dense review histories indexed once in customer/day order, and once
        # in product/customer order. D is enforced inside every aggregation.
        self.u, self.p, self.r = [np.load(path/(k+'.npy'), mmap_mode='r')
                                   for k in ('cust','prod','events')]
        assert (self.u.shape[1], self.p.shape[1], self.r.shape[1]) == (7,16,20)
        self.usr, self.itm, self.d = [np.ascontiguousarray(self.r[:,i], dtype=np.int32)
                                      for i in [0,1,2]]
        self.upos, self.ppos = [np.r_[0,np.bincount(col,minlength=n)].cumsum(dtype=np.int32)
                                 for col,n in [(self.usr,len(self.u)), (self.itm,len(self.p))]]
        self.pidx = np.argsort(self.itm, kind='stable').astype(np.int32)
        lib = path/'libfe.so'
        subprocess.check_call(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off',
                               '-fno-math-errno','-fopenmp','-fPIC','-shared',
                               str(HERE/'features.cpp'),'-o',str(lib)])
        self.lib = ctypes.CDLL(str(lib.resolve()))
        self._fe = self.lib.featurize
        cint, ptr = ctypes.c_int, ctypes.c_void_p
        self._fe.restype = cint
        self._fe.argtypes = [cint]*4+[ptr]*6+[cint,ptr,ptr,cint,ctypes.c_char_p,ptr]
        self.args = [len(self.u),len(self.p),len(self.r)] + [
            v.ctypes.data for v in (self.u,self.p,self.r,self.upos,self.ppos,self.pidx)]
        self.width = None

    def features(self, ids, date):
        assert date <= self.asof
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        args = [day(date)] + self.args + [len(ids), ids.ctypes.data]
        if self.width is None:
            header = self.path / 'columns.txt'
            self.width = self._fe(*args,None,0,str(header).encode(),None)
            names = header.read_text().splitlines()
            assert self.width == len(names) == len(set(names))
            self.keep = np.array([names.index(k) for k in COLUMNS])
        x = np.empty((len(ids),self.width), 'f')
        bands = np.empty((len(ids),24,48), 'f')
        actual = self._fe(*args,x.ctypes.data,self.width,None,bands.ctypes.data)
        assert actual == self.width
        # Keep a compact subset of the generated statistics.
        x = np.take(x, self.keep, axis=1)
        np.nan_to_num(x,copy=False,nan=0,posinf=0,neginf=0)
        return x, bands.astype(np.float16)

    def targets(self, date):
        # Only for dates with known labels. Equivalent to the RelBench SQL:
        # eligibility on (t-91,t], sum all reviewed prices on (t,t+91].
        assert date + 91 * DAY <= self.asof
        d = day(date)
        ids = np.unique(self.usr[(self.d > d-91) & (self.d <= d)])
        m = (self.d > d) & (self.d <= d+91)
        money = self.p[self.itm[m],3]
        y = np.bincount(self.usr[m], weights=money, minlength=len(self.u))[ids]
        return ids, y.astype(np.float32)[:,None]

    def train_table(self, date):
        t = time.time()
        u,y = self.targets(date)
        x,b = self.features(u,date)
        for k,a in [('x',x), ('bands',b), ('y',y)]:
            np.save(self.path/f'{date}_{k}.npy',a)
        print('training snapshot',date,len(u),f'{time.time()-t:.1f}s',flush=True)


def load(path, date, kind):
    return np.load(Path(path)/f'{date}_{kind}.npy', mmap_mode='r')
