import gc
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from config import DATES, DEV, SEED, TABPFN, VAL
from sklearn.metrics import mean_absolute_error, roc_auc_score

random.seed(SEED)
np.random.seed(SEED)
START = time.time()


def log(*args):
    print(f"[{time.time() - START:.1f}s]", *args, flush=True)


REG = {
    "ad-ctr",
    "item-sales",
    "post-votes",
    "user-ltv",
    "item-ltv",
    "driver-position",
    "user-attendance",
    "study-adverse",
    "site-success",
}
TD = pd.Timedelta


def score(task, y, p, name=""):
    if y is None:
        return
    v = (mean_absolute_error if task in REG else roc_auc_score)(y, p)
    log(task, name, round(v, 7), "mean", round(np.mean(p), 6))
    return v


class Data:
    def __init__(self, d):
        self.d = "rel-" + d
        self.path = Path("/input/relbench") / self.d
        self.val, self.test = map(pd.Timestamp, DATES[d])
        self.cut = self.val if VAL else self.test
        self.save = Path("/work/validation" if VAL else "/work/predictions") / self.d
        self.save.mkdir(exist_ok=True, parents=True)
        self.cache = Path("/work/temp" if DEV else "/work/stage") / self.d
        self.cache.mkdir(exist_ok=True, parents=True)
        log(self.d, self.cut)

    def scan(self, name, date=None):
        x = pl.scan_parquet(self.path / "db" / (name + ".parquet"))
        if date:
            x = x.filter(pl.col(date) <= self.cut)
        return x

    def table(self, name, date=None, cols=None):
        x = self.scan(name, date)
        if cols is not None:
            x = x.select(cols)
        return x.collect().to_pandas()

    def query(self, task):
        if VAL:
            # Simulate the same masked input even during development.
            return pd.read_parquet(self.path / "tasks" / task / "val.parquet").iloc[:, :-1]
        return pd.read_parquet(Path("/input/queries") / self.d / (task + ".parquet"))

    def y(self, task):
        # Only for diagnostics; training targets come from earlier DB events.
        if VAL:
            table = pd.read_parquet(self.path / "tasks" / task / "val.parquet")
            return table.iloc[:, -1].to_numpy(dtype=float)

    def emit(self, task, pred):
        p = np.asarray(pred, dtype=np.float64).ravel()
        assert len(p) == len(self.query(task)) and np.isfinite(p).all(), task
        if task not in REG:
            p = p.clip(0, 1)
        score(task, self.y(task), p, "FINAL")
        np.save(self.save / (task + ".npy"), p)
        log("wrote", task)


def as_float(x):
    if isinstance(x, pd.DataFrame):
        x = x.to_numpy(dtype=np.float32, na_value=np.nan)
    elif isinstance(x, pl.DataFrame):
        x = x.to_numpy().astype("f", copy=False)
    else:
        x = np.asarray(x, np.float32)
    return x


def cat(x, y, z, cls=True, n=400, lr=0.05, d=6, l2=3, seed=0, w=None, loss=None, gpu=False, imp=False, **kw):
    from catboost import CatBoostClassifier, CatBoostRegressor

    if gpu and DEV and os.getenv("GPU_FRAC"):
        kw["gpu_ram_part"] = float(os.getenv("GPU_FRAC"))
    model = (CatBoostClassifier if cls else CatBoostRegressor)(
        iterations=n,
        learning_rate=lr,
        depth=d,
        l2_leaf_reg=l2,
        random_seed=seed + SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=10,
        task_type="GPU" if gpu else "CPU",
        loss_function=loss or ("Logloss" if cls else "MAE"),
        **kw,
    )
    model.fit(x, y, sample_weight=w, verbose=False)
    if imp and VAL:
        names = (
            x.columns
            if isinstance(x, pd.DataFrame)
            else imp
            if not isinstance(imp, bool)
            else range(x.shape[1])
        )
        log("cat imp", pd.Series(model.get_feature_importance(), index=names).nlargest(22).round(2).to_dict())
    return model.predict_proba(z, thread_count=10)[:, 1] if cls else model.predict(z, thread_count=10)


def lgb(x, y, z, cls=True, n=300, lr=0.045, leaves=31, mcs=60, seed=0, w=None, loss=None, ff=0.78, **kw):
    import lightgbm as gb

    model = gb.train(
        dict(
            objective=loss or ("binary" if cls else "regression_l1"),
            learning_rate=lr,
            num_leaves=leaves,
            min_data_in_leaf=mcs,
            feature_fraction=ff,
            verbosity=-1,
            num_threads=10,
            seed=seed + SEED,
            force_col_wise=True,
            **kw,
        ),
        gb.Dataset(x, y, weight=w),
        num_boost_round=n,
    )
    return model.predict(z, num_threads=10)


def pfn(x, y, z, cls=True, n=12, seed=0, mode="median", **kw):
    import tabpfn
    import torch

    torch.manual_seed(seed + SEED)
    m = (tabpfn.TabPFNClassifier if cls else tabpfn.TabPFNRegressor)(
        model_path=TABPFN,
        n_estimators=n,
        device="cuda",
        ignore_pretraining_limits=True,
        random_state=seed + SEED,
        **kw,
    )
    m.fit(as_float(x), np.asarray(y, dtype="f"))
    zz = as_float(z)
    # Inference on a fixed, DB-defined population (not the query batch).
    res = np.concatenate(
        [
            m.predict_proba(a)[:, 1] if cls else m.predict(a, output_type=mode)
            for a in np.array_split(zz, max(1, int(np.ceil(len(zz) / 12000))))
        ]
    )
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return res


def xgb_model(x, y, z, cls=True, n=360, lr=0.08, d=6, mcs=60, seed=0, w=None, loss=None, ff=0.78, **kw):
    import xgboost as xgb

    param = dict(
        objective=loss or ("binary:logistic" if cls else "reg:absoluteerror"),
        eta=lr,
        max_depth=d,
        min_child_weight=mcs,
        colsample_bytree=ff,
        subsample=0.84,
        tree_method="hist",
        device="cuda",
        max_bin=128,
        nthread=10,
        seed=SEED + seed,
        **kw,
    )
    mat = xgb.QuantileDMatrix(x, label=y, weight=w, max_bin=128, nthread=10)
    m = xgb.train(param, mat, num_boost_round=n)
    m.set_param({"device": "cpu"})
    return m.inplace_predict(z)
