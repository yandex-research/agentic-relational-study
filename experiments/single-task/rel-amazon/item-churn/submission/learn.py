"""Join only the requested feature columns of a list of snapshots."""
import numpy as np
import polars as pl
import datetime as dt
from data import WORK, to_date


def load_frame(times, blocks=('h',), static=('static',), remove=(), incldate=True, columns=None):
    times = list(map(int, times))
    f = []
    y = []
    if columns is not None:
        wanted = set(columns)
        cols = {}
        for b in list(static) + list(blocks):
            schema = pl.read_parquet_schema(WORK/(f'{b}.parquet' if b in static else f'{b}{times[0]}.parquet'))
            cols[b] = [k for k in schema if k in wanted]
    else:
        cols = {b:None for b in list(static) + list(blocks)}
    statics = [pl.read_parquet(WORK/f'{s}.parquet', columns=cols[s]) for s in static if cols[s] != []]
    st = pl.concat(statics, how='horizontal') if statics else None
    for t in times:
        y.append(pl.read_parquet(WORK/f'y{t}.parquet'))
        x = pl.concat([pl.read_parquet(WORK/f'{b}{t}.parquet',
            columns=cols[b]) for b in blocks if cols[b] != []], how='horizontal')
        if st is not None:
            x = x.hstack(st[y[-1]['p']])
        if incldate:
            phase = (to_date(t) - dt.date(to_date(t).year, 1, 1)).days/365*2*np.pi
            x = x.with_columns(pl.lit(float(t)).alias('time'),
                pl.lit(np.cos(phase)).alias('cos'), pl.lit(np.sin(phase)).alias('sin'))
        if columns is not None:
            x = x.select(columns)
        f.append(x.drop(*remove, strict=False).cast(pl.Float32))
    return pl.concat(f, rechunk=True), pl.concat(y, rechunk=True)
