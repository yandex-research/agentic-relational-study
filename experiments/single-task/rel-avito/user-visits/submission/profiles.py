import ctypes as C
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from events import DAY


class Profiles:
    def __init__(self, users, log, out):
        cpp = Path(__file__).with_name('features.cpp')
        libpath = Path(out).absolute()/'features.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fopenmp',str(cpp),'-o',str(libpath)],check=True)
        self.lib = C.CDLL(str(libpath))
        self.lib.features.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_int]
        self.lib.features.restype = None
        self.users = users
        self.log = np.require(log, dtype=np.int32, requirements=['C'])
        assert self.log.shape[1]==15
        self.offset = np.searchsorted(log[:,0],np.arange(len(users)+1)).astype(np.int32)
        buf=C.create_string_buffer(100000)
        n=self.lib.names(buf,len(buf))
        self.columns=buf.value.decode().split()
        assert n==len(self.columns)==len(set(self.columns)), pd.Series(self.columns).value_counts().head()

    def generate(self,cut, history=0):
        x = np.empty((len(self.users),len(self.columns)),dtype='f')
        self.lib.features(self.log.ctypes.data, self.offset.ctypes.data, len(x), round(cut*DAY),
                          round(history*DAY), x.ctypes.data, x.shape[1])
        return pd.DataFrame(x,columns=self.columns)

    def daily(self,nd):
        buf=C.create_string_buffer(100000)
        n=self.lib.daily_names(buf,len(buf));keys=buf.value.decode().split()
        assert n==len(keys)==len(set(keys)), pd.Series(keys).value_counts().head()
        x = np.empty((len(self.users),nd,n),dtype='f')
        self.lib.daily_features.argtypes = self.lib.features.argtypes[:4]+self.lib.features.argtypes[5:]
        self.lib.daily_features.restype = None
        self.lib.daily_features(self.log.ctypes.data, self.offset.ctypes.data, len(x), nd, x.ctypes.data, x.shape[-1])
        return x,keys

    def tokens(self,gap=1200):
        buf=C.create_string_buffer(100000)
        n=self.lib.token_names(buf,len(buf));keys=buf.value.decode().split()
        assert n==len(keys)==len(set(keys)), pd.Series(keys).value_counts().head()
        u,t=self.log[:,:2].T
        first=(np.diff(u)!=0)|(np.diff(t)>gap)|(np.diff(np.maximum(t-1,0)//DAY)!=0)
        boundaries=np.r_[0,np.flatnonzero(first)+1,len(u)].astype(np.int32)
        ids=u[boundaries[:-1]]
        indptr=np.searchsorted(ids,np.arange(len(self.users)+1)).astype(np.int32)
        x=np.empty((len(ids),n),dtype=np.float32)
        self.lib.token_features.argtypes = self.lib.features.argtypes[:3]+[C.c_void_p]*3+[C.c_int]
        self.lib.token_features.restype = None
        self.lib.token_features(self.log.ctypes.data, self.offset.ctypes.data, len(self.users),indptr.ctypes.data,boundaries.ctypes.data,x.ctypes.data,n)
        return x,keys,ids
