"""Inductive, offline TabPFN predictions. Preprocessing fit on training rows only."""

import gc
import os

import numpy as np
from core import log


def tab(x, y, z, seed=0, estimators=4, reg=False):
    os.environ.update(HF_HUB_OFFLINE="1", TABPFN_DISABLE_TELEMETRY="1")
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    cls = TabPFNRegressor if reg else TabPFNClassifier
    model = cls(
        n_estimators=estimators,
        model_path="/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors",
        device="cuda",
        ignore_pretraining_limits=True,
        fit_mode="fit_with_cache",
        random_state=seed,
    )
    model.fit(x, y)
    log("tabpfn fit", x.shape, z.shape)
    infer = (
        (lambda v: model.predict(v, output_type="median"))
        if reg
        else (lambda v: model.predict_proba(v)[:, 1])
    )
    out = np.concatenate([infer(z[i : i + 4096]) for i in range(0, len(z), 4096)])
    model = None
    gc.collect()
    torch.cuda.empty_cache()
    return out
