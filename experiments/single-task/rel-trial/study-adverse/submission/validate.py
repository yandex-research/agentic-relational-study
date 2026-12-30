"""Optional reproduction of temporal validation: python validate.py [2020 2019 ...]"""
import sys
from run import database, predict
import numpy as np
import pandas as pd


def evaluate(year):
    split = 'val' if year == 2020 else 'train'
    data = pd.read_parquet(database.ROOT / 'tasks/study-adverse' / (split+'.parquet'))
    data = data.loc[data.timestamp.dt.year == year]
    cutoff = data.timestamp.iloc[0]
    assert (data.timestamp == cutoff).all()
    assert cutoff + pd.Timedelta(days=365) <= database.TEST_DATE
    report = {}
    pred = predict(data[['nct_id','timestamp']], cutoff, report=report)
    y = data.num_of_adverse_events.to_numpy()
    for tag, values in report.items():
        print(year, tag, np.mean(abs(values.loc[data.nct_id].to_numpy()-y)), flush=True)
    print(year, 'N', len(y), 'MAE', np.mean(abs(pred-y)), flush=True)


if __name__ == '__main__':
    for y in sys.argv[1:] or ['2020']:
        evaluate(int(y))
