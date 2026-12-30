"""Run the frozen temporal backtests. No evaluation queries are needed."""
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from data import CUTOFF, WINDOW, official_val, records, windows
from model import Forecast, calibrate
from run import run


def evaluate(origin):
    model = Forecast(origin)
    a, b = calibrate(origin)
    past = records(origin)
    last = past[past.year == origin - 1]
    if origin == 2005:
        val = official_val()
    else:
        val = windows(records(origin + 3), origin, origin + 3)
    assert val.date.min() >= pd.Timestamp(origin, 1, 1)
    assert val.date.max() + WINDOW <= pd.Timestamp(CUTOFF, 1, 1)
    queries = val[['date', 'driverId']]
    pred = expit(a + b * model.score(queries))

    def auc(p):
        return roc_auc_score(val.qualifying, p)

    def change(**options):
        # Only vary projection parameters that do not affect fitting.
        other = copy(model)
        other.config = replace(model.config, **options)
        return auc(other.score(queries))

    # Check order, subsetting and duplicate invariance.
    sub = np.random.default_rng(0).choice(len(val), len(val) // 2, replace=True)
    np.testing.assert_allclose(pred[sub], expit(a + b * model.score(queries.iloc[sub])),
                               rtol=0, atol=1e-14)
    if origin == 2005:
        # Exercise the entry point's masked-parquet -> npy path on validation.
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / 'masked.parquet'
            dst = Path(tmp) / 'out' / 'driver-top3.npy'
            queries.to_parquet(src, index=False)
            run(origin, src, dst)
            np.testing.assert_allclose(np.load(dst, allow_pickle=False), pred,
                                       rtol=0, atol=1e-12)

    previous_rate = last.groupby('driverId').top.mean()
    previous_form = np.exp(-(last.q - 1) / 5).groupby(last.driverId).mean()
    return {
        'origin': origin,
        'rows': len(val),
        'prev_top3': auc(queries.driverId.map(previous_rate).fillna(0)),
        'prev_form': auc(queries.driverId.map(previous_form).fillna(0)),
        'no_links': change(affiliation_weight=0.),
        'carry_car_form': change(car_form_weight=1.),
        'no_calendar': change(exposure_weight=0.),
        'no_shrink': change(uncertainty=0.),
        'final': auc(pred),
    }


if __name__ == '__main__':
    results = pd.DataFrame(evaluate(year) for year in (1998, 2002, 2005, 2007))
    print(results.round(5).to_string(index=False))
