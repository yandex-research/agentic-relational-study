"""Lightweight reductions on sorted panels. IDs need only be unique within a snapshot."""

import numpy as np
import pandas as pd


class Group:
    def __init__(self, id):
        self.s = np.r_[0, np.flatnonzero(id[1:] != id[:-1]) + 1]
        self.cnt = np.diff(np.r_[self.s, len(id)])
        self.e = self.s + self.cnt - 1
        self.id = id[self.s]

    def sum(self, x):
        return np.add.reduceat(x, self.s)

    def mean(self, x):
        return self.sum(x) / self.cnt

    def std(self, x):
        x = x.astype(np.float64, copy=False)
        return np.maximum(0, self.mean(x * x) - self.mean(x) ** 2) ** 0.5

    def min(self, x):
        return np.minimum.reduceat(x, self.s)

    def max(self, x):
        return np.maximum.reduceat(x, self.s)

    def nunique(self, x):
        # Unique values per group; numeric, no missing values
        v = np.repeat(np.arange(len(self.s), dtype="int32"), self.cnt).astype("int64")
        key = v * (int(x.max()) - int(x.min()) + 1) + x
        return self.sum(~pd.Series(key).duplicated().to_numpy())

    def nth(self, x, n=1, default=np.nan):
        return np.where(self.cnt >= n, x[np.minimum(self.s + n - 1, self.e)], default)

    def agg(self, D, k, x, ops="mean min max last"):
        for op in ops.split():
            if op == "last":
                a = x[self.s]
            elif op == "first":
                a = x[self.e]
            else:
                a = getattr(self, op)(x)
            D[k + "_" + op] = a

    def age(self, D, k, age):
        D[k + "n"] = self.cnt
        D[k + "last"] = age[self.s]
        D[k + "first"] = age[self.e]
        D[k + "life"] = age[self.e] - age[self.s]
        D[k + "mean"] = self.mean(age)
        D[k + "std"] = self.std(age)
        gap = np.diff(age, prepend=age[0])
        gap[self.s] = 0
        D[k + "days"] = self.sum(gap > 0) + 1
        D[k + "gapmax"] = self.max(gap)
        D[k + "gapmu"] = D[k + "life"] / np.maximum(D[k + "days"] - 1, 1)
        D[k + "freq"] = self.cnt / (1 + D[k + "first"])
        D[k + "late"] = D[k + "last"] / (1 + D[k + "gapmu"])


def dense(n, ind, val, fill=0, dtype=np.float32):
    x = np.full(n, fill, dtype)
    x[ind] = val
    return x


def keys(x):
    return pd.factorize(x, use_na_sentinel=False)[0].astype("int32")
