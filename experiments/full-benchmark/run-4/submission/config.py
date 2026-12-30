"""Shared run configuration. Model and ensemble hyperparameters live by the fits."""

import os

SEED = int(os.environ.get("EVALUATION_SEED", "0"))
VAL = os.environ.get("VALIDATE", "0") == "1"
DEV = VAL and os.environ.get("CACHE", "0") == "1"

# Order is also the sequential execution order. Each pair is the
# validation freeze and test freeze, respectively (inclusive dates).
DATES = {
    "f1": ["2005-01-01", "2010-01-01"],
    "event": ["2012-11-21", "2012-11-29"],
    "avito": ["2015-05-08", "2015-05-14"],
    "trial": ["2020-01-01", "2021-01-01"],
    "stack": ["2020-10-01", "2021-01-01"],
    "hm": ["2020-09-07", "2020-09-14"],
    "amazon": ["2015-10-01", "2016-01-01"],
}
TABPFN = "/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors"
