"""Customer co-review graph summaries, keyword scores and review time bins."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '10')
import numpy as np
import polars as pl
from pathlib import Path
import ctypes as ct
import subprocess
from features import ptr, feat_file
from data import CACHE
from moretext import more_text, TEXT2


WINS = np.array([1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 25, 30, 35, 42, 49, 56, 63, 70, 77, 84, 91, 105, 119, 140, 168, 196, 224, 252, 280, 308, 336, 364, 420, 500, 630, 730], dtype=np.int32)
CH = 16

def behavior_file(t, tr):
    return CACHE/('behavior_'+feat_file(t, tr).name)
def trajectory_file(t, tr):
    return CACHE/('trajectory_'+feat_file(t, tr).stem+'.npz')

class Behavior:
    def __init__(self, e):
        self.e = e
        source = Path(__file__).with_name('behavior.cpp')
        so = CACHE/'behavior.so'
        if not so.exists() or so.stat().st_mtime<source.stat().st_mtime:
            subprocess.run(['g++', '-std=c++17', '-O3', '-ffast-math', '-fPIC', '-shared', '-fopenmp', str(source), '-o', str(so)], check=True)
        self.lib = ct.CDLL(str(so))
        n = len(e.dd)
        x = more_text().head(n)
        self.more = np.ascontiguousarray(x.to_numpy()[e.idx], dtype=np.uint8)
        self.nu = int(e.data[:, 1].max())+1
        daily = np.bincount(e.dd).astype(float)
        cum = np.r_[0, daily.cumsum()]
        ix = np.arange(len(daily))+1
        recent = (cum[ix]-cum[np.maximum(0, ix-28)])/np.minimum(ix, 28)
        self.prompt = np.log((daily+1)/(recent+1)).astype('float32')
    def generate(self, t, train):
        e = self.e
        assert t <= e.end
        pids = pl.read_parquet(feat_file(t, train), columns=['pid', 'age', 'c91'])
        idx = pids['pid'].to_numpy()
        cnt = e.counts(-1, t).astype('int32')
        cn = 'past rc upop recent change rate launch early late star vr free rating solo act len'.split()
        keys = ['gr_'+s for s in cn]+['tx_'+s for s in TEXT2]+['mail', 'rush']
        cols = [name+str(k) for k in [91, 4096] for name in keys]
        if not behavior_file(t, train).exists():
            v = np.empty((len(idx), len(cols)), 'float32')
            self.lib.graph(t, e.np, self.nu, ptr(e.offset), ptr(e.data), ptr(e.extra), ptr(self.more), ptr(cnt), len(idx), ptr(idx), ptr(self.prompt), ptr(v))
            df = pl.DataFrame(dict(zip(cols, v.T)))
            file = behavior_file(t, train)
            tmp = file.with_suffix('.tmp')
            df.write_parquet(tmp, compression='lz4')
            tmp.replace(file)
        if not trajectory_file(t, train).exists():
            pids = pids.filter((pl.col('age') >= 0)&((pl.col('c91') >= 4)|(pl.col('age')<240)))
            idx = pids['pid'].to_numpy()
            v = np.empty((len(idx), len(WINS), CH), 'float32')
            self.lib.trajectory(t, ptr(e.offset), ptr(e.data), ptr(e.extra), ptr(self.more), ptr(cnt), len(idx), ptr(idx), len(WINS), ptr(WINS), ptr(v))
            file = trajectory_file(t, train)
            tmp = file.with_suffix('.tmp.npz')
            np.savez(tmp, ids=idx, hist=v.astype('float16'))
            tmp.replace(file)
