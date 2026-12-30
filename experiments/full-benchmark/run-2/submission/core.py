"""I/O and common model wrappers. All data access is local."""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import mean_absolute_error, roc_auc_score

DAYS = timedelta(days=1)
DATES = dict(
    stack=("2020-10-01", "2021-01-01"),
    amazon=("2015-10-01", "2016-01-01"),
    hm=("2020-09-07", "2020-09-14"),
    avito=("2015-05-08", "2015-05-14"),
    f1=("2005-01-01", "2010-01-01"),
    trial=("2020-01-01", "2021-01-01"),
    event=("2012-11-21", "2012-11-29"),
)
REG = {
    "driver-position",
    "user-attendance",
    "ad-ctr",
    "item-sales",
    "post-votes",
    "user-ltv",
    "item-ltv",
    "study-adverse",
    "site-success",
}
T0 = time.time()


def log(*a):
    print("[%.1fs]" % (time.time() - T0), *a, flush=True)


class Data:
    def __init__(self, name, valid):
        self.valid = valid
        self.name = name
        self.ds = "rel-" + name
        self.root = Path("/input/relbench") / self.ds
        self.cut = datetime.fromisoformat(DATES[name][0 if valid else 1])

    def scan(self, name):
        import pyarrow.parquet as pq

        file = self.root / "db" / (name + ".parquet")
        t = json.loads(pq.ParquetFile(file).schema_arrow.metadata[b"time_col"])
        tab = pl.scan_parquet(file)
        if t:
            tab = tab.filter(pl.col(t) <= self.cut)
        return tab

    def db(self, name):
        return self.scan(name).collect()

    def labels(self, task, split="train"):
        return pl.read_parquet(self.root / "tasks" / task / (split + ".parquet"))

    def train(self, task):
        return pl.concat(
            [self.labels(task, k) for k in (["train"] if self.valid else ["train", "val"])],
            how="vertical_relaxed",
        )

    def query(self, task):
        if self.valid:
            return self.labels(task, "val")[:, :-1]
        return pl.read_parquet(Path("/input/queries") / self.ds / (task + ".parquet"))

    def save(self, task, pred):
        pred = np.asarray(pred, dtype=float).reshape(-1)
        assert len(pred) == self.query(task).height and np.isfinite(pred).all(), task
        if task not in REG:
            pred = pred.clip(0, 1)
        if self.valid:
            y = self.labels(task, "val")[:, -1].to_numpy()
            score = (mean_absolute_error if task in REG else roc_auc_score)(y, pred)
            log("VALID", self.ds, task, "%.8f" % score, "means %.6g %.6g" % (pred.mean(), y.mean()))
        path = Path("/work/validation" if self.valid else "/work/predictions") / self.ds
        path.mkdir(exist_ok=True, parents=True)
        np.save(path / (task + ".npy"), pred)
        log("saved", task, len(pred))


def mat(d, cols):
    return d.select(pl.col(cols).cast(pl.Float32)).to_numpy(order="fortran")


def cat(x, y, z, loss="Logloss", n=300, depth=6, lr=0.07, seed=0, weight=None, gpu=False, **kw):
    import catboost as cb

    params = dict(
        loss_function=loss,
        learning_rate=lr,
        depth=depth,
        random_seed=seed,
        iterations=n,
        thread_count=10,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=3.0,
        border_count=128,
    )
    if gpu:
        params.update(task_type="GPU", devices="0", gpu_ram_part=0.55)
    params.update(kw)
    model = cb.CatBoost(params)
    model.fit(x, y, sample_weight=weight)
    return (
        model.predict(z, prediction_type="Probability")[:, 1]
        if loss in ("Logloss", "CrossEntropy")
        else model.predict(z)
    )


def lgb(x, y, z, loss="binary", n=300, leaves=31, lr=0.06, seed=0, weight=None, **kw):
    import lightgbm as lgbm

    params = dict(
        objective=loss,
        num_threads=10,
        learning_rate=lr,
        num_leaves=leaves,
        seed=seed,
        verbosity=-1,
        feature_fraction=0.8,
        min_data_in_leaf=50,
        lambda_l2=1.0,
        force_col_wise=True,
    )
    params.update(kw)
    model = lgbm.train(params, lgbm.Dataset(x, label=y, weight=weight), num_boost_round=n)
    return model.predict(z, num_threads=10)
