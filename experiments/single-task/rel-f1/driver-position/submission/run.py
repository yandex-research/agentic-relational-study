"""Entry point for rel-f1/driver-position."""

import os
from pathlib import Path

# Small matrix operations, no parallel reduction needed.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

from forecast import project
from history import results_before, snapshot
from ranks import Environment, forecast

TASK = 'rel-f1/driver-position'
QUERY = Path('/input/queries') / (TASK + '.parquet')
OUT = Path('/work/predictions') / (TASK + '.npy')


class Model:
    def __init__(self, origin):
        self.origin = origin
        history = results_before(origin)
        self.environment = Environment.fit(history, origin)
        self.drivers = snapshot(history, origin)

    def predict_one(self, driver_id, date):
        d = self.drivers[int(driver_id)]
        when = pd.Timestamp(date)
        h = when.year - self.origin
        assert h >= 0
        age = (when - d.dob).days / 365.25
        field = self.environment.field(h)
        pace = project(d, h, age, field[2] / 6.)
        return forecast(pace, field, self.environment.beta)

    def predict(self, queries):
        return np.fromiter((self.predict_one(i, t) for i, t in
                           zip(queries.driverId, queries.date, strict=True)), dtype=np.float64)


def main():
    # Estimation is deterministic. The evaluation seed defaults to zero.
    np.random.seed(int(os.environ.get('EVALUATION_SEED', '0')))
    model = Model(2010)
    queries = pd.read_parquet(QUERY, columns=['date', 'driverId'])
    pred = model.predict(queries)
    assert pred.shape == (len(queries),) and np.isfinite(pred).all()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    np.save(OUT, pred)


if __name__ == '__main__':
    main()
