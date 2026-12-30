"""Independently verify and score files produced by VALIDATE=1 python run.py."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from common import DATES, REG
from sklearn.metrics import mean_absolute_error, roc_auc_score

HORIZON = {"amazon": 91, "avito": 4, "event": 7, "hm": 7, "stack": 91, "trial": 365}


def main():
    root = Path("/work/validation")
    print("| Database | Task | N | Metric | Validation |")
    print("|---|---|---:|---|---:|")
    seen = set()
    for key, (start, end) in sorted(DATES.items()):
        dataset = "rel-" + key
        directory = Path("/input/relbench") / dataset / "tasks"
        for path in sorted(directory.glob("*/val.parquet")):
            task = path.parent.name
            data = pd.read_parquet(path)
            if key == "f1":
                delta = 60 if task == "driver-position" else 30
                times = data.date
            else:
                delta = HORIZON[key]
                times = data.timestamp
            assert times.ge(pd.Timestamp(start)).all(), path
            assert times.max().to_pydatetime() + timedelta(days=delta) <= pd.Timestamp(end).to_pydatetime(), (
                path
            )
            target = data.iloc[:, -1].to_numpy(dtype=float)
            p = np.load(root / dataset / (task + ".npy"), allow_pickle=False)
            assert p.shape == target.shape and np.issubdtype(p.dtype, np.number), path
            assert np.isfinite(p).all(), path
            if task in REG:
                metric, value = "MAE", mean_absolute_error(target, p)
            else:
                assert np.all((0 <= p) & (p <= 1)), path
                metric, value = "AUROC", roc_auc_score(target, p)
            print(f"| {dataset} | {task} | {len(p):,} | {metric} | {value:.6f} |")
            seen.add((dataset, task))
    assert len(seen) == 21


if __name__ == "__main__":
    main()
