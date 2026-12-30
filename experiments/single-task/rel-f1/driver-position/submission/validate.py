"""Reproduce the backtests without the evaluation file."""

from datetime import timedelta

from run import Model
from history import ROOT

import numpy as np
import pandas as pd


def main():
    p = ROOT / 'tasks' / 'driver-position'
    val = pd.read_parquet(p / 'val.parquet')
    train = pd.read_parquet(p / 'train.parquet')
    for origin in [1995, 2000, 2005, 2007]:
        start = pd.Timestamp(origin, 1, 1)
        end = pd.Timestamp(min(origin+5, 2010), 1, 1)
        labels = train if origin < 2005 else val
        q = labels[(labels.date >= start) & (labels.date <= end - timedelta(days=60))]
        if origin == 2005:
            assert len(q) == len(val)
        model = Model(origin)
        x = q[['date', 'driverId']]
        pred = model.predict(x)
        assert len(pred) == len(q) and np.isfinite(pred).all()
        assert np.array_equal(model.predict(x.iloc[::-1]), pred[::-1])
        for i in [0, len(q)//2, len(q)-1]:
            assert model.predict(x.iloc[[i]])[0] == pred[i]
        cold = np.array([model.drivers[i].n == 0 for i in q.driverId])
        error = np.abs(pred - q.position.to_numpy())
        print(f'{origin} to {end.year-1}: {len(q)} examples, MAE {error.mean():.5f}, '
              f'known {error[~cold].mean():.5f}, cold {error[cold].mean():.5f}')
        if origin == 2005:
            for year in range(2005, 2010):
                select = q.date.dt.year == year
                print(f'  {year}: {error[select].mean():.5f}')


if __name__ == '__main__':
    main()
