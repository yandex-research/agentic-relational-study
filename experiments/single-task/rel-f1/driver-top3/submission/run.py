"""Offline entry point for rel-f1 / driver-top3."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from data import CUTOFF
from model import Config, Forecast, calibrate

QUERIES = Path('/input/queries/rel-f1/driver-top3.parquet')
OUTPUT = Path('/work/predictions/rel-f1/driver-top3.npy')


def run(origin, query_path, output_path):
    np.random.seed(int(os.environ.get('EVALUATION_SEED', '0')))
    config = Config()
    model = Forecast(origin, config)
    intercept, slope = calibrate(origin, config)
    queries = pd.read_parquet(query_path, columns=['date', 'driverId'])
    probabilities = expit(intercept + slope * model.score(queries))
    if probabilities.shape != (len(queries),) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid probabilities')
    output_path.parent.mkdir(exist_ok=True, parents=True)
    np.save(output_path, probabilities, allow_pickle=False)


if __name__ == '__main__':
    run(CUTOFF, QUERIES, OUTPUT)
