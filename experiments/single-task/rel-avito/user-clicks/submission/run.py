"""Offline entry point: python /input/submission/run.py"""
import os
from pathlib import Path

os.environ['POLARS_MAX_THREADS']='10'
os.environ['OMP_NUM_THREADS']='8'
os.environ['OPENBLAS_NUM_THREADS']='3'
os.environ['MKL_NUM_THREADS']='3'

import numpy as np
import pandas as pd
import pipeline
from events import TEST_DAY


def main(query_path='/input/queries/rel-avito/user-clicks.parquet',
         output_path='/work/predictions/rel-avito/user-clicks.npy'):
    seed=int(os.environ.get('EVALUATION_SEED','0'))
    fit=pipeline.fit(TEST_DAY,seed)
    prob=pipeline.scores(fit,shifted=True)
    assert np.isfinite(prob).all() and 0<=prob.min() and prob.max()<=1
    # No query information is used until this final per-identifier lookup.
    user_ids=pd.read_parquet(query_path,columns=['UserID']).UserID.to_numpy(dtype='int64')
    output=Path(output_path)
    output.parent.mkdir(exist_ok=True,parents=True)
    np.save(output,prob[user_ids])


if __name__=='__main__':
    main()
