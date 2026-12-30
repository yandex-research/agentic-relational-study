"""Shared indexed RFM, basket, trend and other-end-of-edge features."""

import ctypes
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from core import log

c = pl.col
EPOCH = datetime(1970, 1, 1)


def day(t):
    return (t - EPOCH).days


def compiler():
    fp = "/work/history.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-fPIC",
            "-fopenmp",
            "-shared",
            str(Path(__file__).with_name("history.cpp")),
            "-o",
            fp,
        ],
        check=True,
    )
    return ctypes.CDLL(fp)


def address(x):
    return ctypes.c_void_p(x.ctypes.data)


def dense(df):
    return np.ascontiguousarray(
        df.select(pl.all().cast(pl.Float32).fill_null(-1).fill_nan(-1)).to_numpy(order="c")
    )


class Index:
    def __init__(self, frame, n, items):
        key = "pid" if items else "uid"
        frame = frame.sort([key, "day", "uid" if items else "pid"], maintain_order=True)
        ptr = np.empty(n + 1, dtype=np.int32)
        ptr[0] = 0
        ptr[1:] = np.cumsum(np.bincount(frame[key].to_numpy(), minlength=n))
        self.ptr = ptr
        self.data = dense(frame.drop(key))
        assert self.data.shape[1] == 12

    def aggregate(self, lib, amz, t):
        ft = np.zeros((len(self.ptr) - 1, 16), np.float32)
        lib.opposite(
            int(amz), int(t), len(ft), address(self.ptr), address(self.data), 12, address(ft)
        )
        return ft

    def generate(self, lib, amz, users, t, ids, op, static):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        assert ids.min() >= 0 and ids.max() < len(self.ptr) - 1
        out = np.empty((len(ids), 512), np.float32)
        n = lib.history(
            int(amz),
            int(users),
            int(t),
            len(ids),
            address(ids),
            address(self.ptr),
            address(self.data),
            12,
            address(op),
            address(static),
            static.shape[1],
            address(out),
            512,
        )
        assert 0 < n <= 512
        return out[:, :n]


def aggregate(by, x):
    return np.bincount(by, weights=x)[by].astype(np.float32)


def groups(arr, keys, amazon, t, user=False):
    # Contemporaneous popularity/seasonality of related products, etc.
    result = []
    for key in keys:
        k = np.asarray(key, dtype=np.int32)
        k = k - k.min()
        size = np.bincount(k)[k].astype(np.float32)
        active = aggregate(k, arr[:, 4] > 0)
        volumes = aggregate(k, arr[:, 4])
        prev = aggregate(k, arr[:, 5])
        hist = aggregate(k, arr[:, 6])
        total = aggregate(k, arr[:, 0])
        sales = aggregate(k, arr[:, 12])
        result.extend(
            [
                size,
                active,
                volumes,
                prev,
                hist,
                total,
                sales,
                volumes / (1 + prev),
                volumes / (1 + hist),
                volumes / (1 + active),
                arr[:, 4] / (1 + volumes),
                arr[:, 12] / (1 + sales),
            ]
        )
        if not user:
            new = aggregate(k, (arr[:, 4] > 0) & (arr[:, 2] < (91 if amazon else 7)))
            fr = aggregate(k, arr[:, 5] > 0)
            result.extend(
                [new, fr, (active - new) / (1 + fr), volumes / (1 + total), new / (1 + active)]
            )
    return result


def calendar(t):
    # payroll proximity, season and holiday effects
    return [
        t.month,
        (t - datetime(t.year, 1, 1)).days,
        t.day,
        (25 - t.day) % 31,
        (t.day >= 18 and t.day <= 24),
        (t.day >= 25 or t.day < 4),
        int(t.month in (1, 7)),
        (datetime(t.year, 12, 25) - t).days,
    ]


def build(d, user, prod, data, keys_u, keys_p):
    amazon = d.name == "amazon"
    H = 91 if amazon else 7
    lib = compiler()
    us, pr = dense(user), dense(prod)
    nu, npd = len(us), len(pr)
    log("tables", us.shape, pr.shape, data.shape)
    ix_u = Index(data, nu, False)
    ix_p = Index(data, npd, True)
    del data
    tasks = (
        ["user-churn", "item-churn", "user-ltv", "item-ltv"]
        if amazon
        else ["user-churn", "item-sales"]
    )
    itk = "product_id" if amazon else "article_id"
    usk = "customer_id"
    labs = {k: d.train(k) for k in tasks}
    dates = sorted(
        t
        for t in labs["user-churn"]["timestamp"].unique().to_list()
        if t >= datetime(2012, 10, 1) and (d.cut - t).days >= H
    )
    dates = dates if amazon else dates[3:]
    log("periods", len(dates))
    if amazon:
        from audience import Audience

        audience = Audience(d)
    paths = []
    # Store vertically aligned, independent task matrices. Within a period,
    # the two user tasks share one matrix indexed by customer id.
    for t in [d.cut] + dates[::-1]:
        now = day(t)
        cal = calendar(t)
        labels = {
            k: d.query(k) if t == d.cut else labs[k].filter(c("timestamp") == t) for k in tasks
        }
        # Other-end history statistics for all nodes, not just queries.
        pu = ix_u.aggregate(lib, amazon, now)
        pp = ix_p.aggregate(lib, amazon, now)
        for users in (True, False):
            head = "user-" if users else "item-"
            key = usk if users else itk
            names = [k for k in tasks if k.startswith(head)]
            # Always generate the full product feature table. For customers,
            # each row is evaluated separately with the frozen product stats.
            if users:
                ids = labels["user-churn"][key].to_numpy().astype(np.int32)
                selfdata = ix_u.generate(lib, amazon, True, now, ids, pp, pr)
                cols = [us[ids], selfdata]
                peers = groups(pu, keys_u, amazon, t, True)
            else:
                ids = np.arange(len(pr), dtype=np.int32)
                selfdata = ix_p.generate(lib, amazon, False, now, ids, pu, us)
                cols = [pr, selfdata]
                peers = groups(pp, keys_p, amazon, t)
            cols.extend([p[ids, None] for p in peers])
            cols.append(np.tile(np.array(cal, np.float32), (len(ids), 1)))
            if users and amazon:
                cols.append(audience.at(t, ids))
            densemat = np.concatenate(cols, axis=1)
            del cols, peers, selfdata
            for name in names:
                frame = labels[name]
                dest = frame[key].to_numpy().astype(np.int32)
                if users:
                    if name == "user-ltv" and t == d.cut:
                        # independent lookups: no assumptions about overlap
                        # with churn queries or their order
                        features = ix_u.generate(lib, amazon, True, now, dest, pp, pr)
                        peers = groups(pu, keys_u, amazon, t, True)
                        ma = np.concatenate(
                            [us[dest], features]
                            + [p[dest, None] for p in peers]
                            + [np.tile(np.array(cal, np.float32), (len(dest), 1))]
                            + [audience.at(t, dest)],
                            axis=1,
                        )
                        del peers, features
                    elif np.array_equal(ids, dest):
                        ma = densemat
                    else:
                        # align TRAINING records by id
                        inverse = np.full(nu, -1, int)
                        inverse[ids] = np.arange(len(ids))
                        assert inverse[dest].min() >= 0
                        ma = densemat[inverse[dest]]
                else:
                    ma = densemat[dest]
                path = Path("/work") / (d.name + "_" + name + "_" + str(now) + ".npy")
                target = None if t == d.cut else frame[:, -1].to_numpy().astype(np.float32)
                # Inactive articles with no recent history almost always have
                # zero conditional median. Thin these in training only.
                if target is not None and not amazon and not users:
                    choice = (pp[dest, 6] > 0) | (
                        np.random.default_rng(now).random(len(dest)) < 0.055
                    )
                    ma = ma[choice]
                    target = target[choice]
                np.save(path, ma)
                paths.append((name, path, target, (d.cut - t).days, len(ma)))
                del ma
            del densemat
        log(t.date(), "done")
    return paths


def load(paths, name):
    xs = [(p, y, w, l) for k, p, y, w, l in paths if k == name]
    z = np.load(xs[0][0])
    y = np.concatenate([v[1] for v in xs[1:]])
    x = np.empty((len(y), z.shape[1]), np.float32)
    age = np.empty(len(y), np.float32)
    i = 0
    for p, _, a, l in xs[1:]:
        x[i : i + l] = np.load(p)
        age[i : i + l] = a
        i += l
    log("load", name, x.shape, z.shape)
    return x, y, z, age
