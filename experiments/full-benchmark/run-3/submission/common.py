"""Shared I/O, scoring and tree learners. No dependencies on query population statistics."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import mean_absolute_error, roc_auc_score

START = time.monotonic()
SEED = int(os.environ.get("EVALUATION_SEED", "0"))
np.random.seed(SEED)
INPUT = Path("/input/relbench")
WORK = Path("/work")
DATES = {
    "amazon": ("2015-10-01", "2016-01-01"),
    "avito": ("2015-05-08", "2015-05-14"),
    "event": ("2012-11-21", "2012-11-29"),
    "f1": ("2005-01-01", "2010-01-01"),
    "hm": ("2020-09-07", "2020-09-14"),
    "stack": ("2020-10-01", "2021-01-01"),
    "trial": ("2020-01-01", "2021-01-01"),
}


def log(*s):
    print("%.1fs" % (time.monotonic() - START), *s, flush=True)


def auc(y, p):
    return roc_auc_score(y, p)


def mae(y, p):
    return mean_absolute_error(y, p)


class Data:
    def __init__(self, dataset, val):
        self.name = "rel-" + dataset
        self.val = val
        self.cut = pd.Timestamp(DATES[dataset][0 if val else 1])
        self.root = INPUT / self.name
        self.work = (
            Path(os.environ.get("RELARENA_SCRATCH", str(WORK / ("dev" if val else "tmp"))))
            / self.name
        )
        self.work.mkdir(exist_ok=True, parents=True)
        self.outdir = WORK / ("validation" if val else "predictions") / self.name
        self.outdir.mkdir(exist_ok=True, parents=True)
        log(self.name, "cutoff", self.cut)

    def db(self, table, time_col=None, cols=None):
        t = pl.scan_parquet(self.root / "db" / f"{table}.parquet")
        if time_col:
            t = t.filter(pl.col(time_col) <= self.cut.to_pydatetime())
        if cols is not None:
            t = t.select(cols)
        return t.collect()

    def train(self, task):
        return pd.concat(
            [
                pd.read_parquet(self.root / "tasks" / task / f"{split}.parquet")
                for split in (["train"] if self.val else ["train", "val"])
            ],
            ignore_index=True,
        )

    def target(self, task):
        assert self.val
        return (
            pd.read_parquet(self.root / "tasks" / task / "val.parquet")
            .iloc[:, -1]
            .to_numpy(dtype=np.float64)
        )

    def query(self, task):
        if self.val:
            return (
                pd.read_parquet(self.root / "tasks" / task / "val.parquet")
                .iloc[:, :-1]
                .reset_index(drop=True)
            )
        return pd.read_parquet(f"/input/queries/{self.name}/{task}.parquet").reset_index(drop=True)

    def output(self, task, pred, binary=False):
        p = np.asarray(pred, dtype=np.float64).ravel()
        assert len(p) == len(self.query(task)) and np.isfinite(p).all(), task
        if binary:
            p = p.clip(0, 1)
        if self.val:
            y = self.target(task)
            log(
                "SCORE",
                self.name,
                task,
                "%.8f" % ((auc if binary else mae)(y, p)),
                "mean",
                p.mean(),
                "true",
                y.mean(),
            )
        np.save(self.outdir / f"{task}.npy", p)
        log("saved", task)


def cat(
    x,
    y,
    q,
    binary=True,
    it=350,
    depth=6,
    lr=0.07,
    seed=0,
    wt=None,
    loss=None,
    params=None,
    verbose=False,
):
    import catboost as cb

    params = {} if params is None else dict(params)
    loss = loss or ("Logloss" if binary else "MAE")
    p = dict(
        iterations=it,
        depth=depth,
        learning_rate=lr,
        random_seed=seed + SEED,
        thread_count=11,
        loss_function=loss,
        verbose=verbose,
        allow_writing_files=False,
        l2_leaf_reg=3.0,
    )
    p.update(params)
    model = (cb.CatBoostClassifier if binary else cb.CatBoostRegressor)(**p)
    model.fit(x, y, sample_weight=wt)
    out = model.predict_proba(q)[:, 1] if binary else model.predict(q)
    return out


def xgb(
    x,
    y,
    q,
    binary=True,
    it=350,
    depth=7,
    lr=0.065,
    seed=0,
    wt=None,
    loss=None,
    params=None,
):
    import xgboost as xg

    p = dict(
        objective=loss or ("binary:logistic" if binary else "reg:absoluteerror"),
        max_depth=depth,
        eta=lr,
        device="cuda",
        tree_method="hist",
        seed=seed + SEED,
        nthread=10,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.78,
        reg_lambda=4,
        max_bin=128,
    )
    if params is not None:
        p.update(params)
    model = xg.train(
        p,
        xg.QuantileDMatrix(np.asarray(x), y, weight=wt, max_bin=p["max_bin"], nthread=10),
        num_boost_round=it,
    )
    out = model.predict(xg.DMatrix(np.asarray(q), nthread=10))
    return out


def tab_context(x, y, q, binary=True):
    """Stored context; q here is a table of ALL candidates in DB key order,
    computed before reading any queries, not a set of evaluation examples.
    No group columns, fingerprinting, or transductive transforms.
    """
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    import gc
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    model_path = "/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors"
    estimator = TabPFNClassifier if binary else TabPFNRegressor
    c = estimator(
        model_path=model_path,
        device="cuda",
        fit_mode="fit_with_cache",
        n_estimators=3 if binary else 4,
        random_state=SEED,
        ignore_pretraining_limits=True,
        inference_config={"FINGERPRINT_FEATURE": False},
    )
    c.fit(x.to_numpy(), y.astype(int) if binary else y)
    v = q.to_numpy()

    def predict(model, block):
        if binary:
            return model.predict_proba(block)[:, 1]
        return model.predict(block, output_type="median")

    p = np.concatenate([predict(c, v[j : j + 4096]) for j in range(0, len(v), 4096)])
    del c
    gc.collect()
    torch.cuda.empty_cache()
    return p
