"""Compact historical profiles of every item for computing related-book statistics."""

import polars as pl

from data import CACHE

FIELDS = 'age cnt c7 c28 c91 c182 c365 c730 q1 q2 q3 e90 e25 init7 init30 init91 max7 max28 max91 p7 p28 p91 firstv first3 firstweek5 firststar rt4096 vr4096 star4096 gift4096 upop4096 sameauth4096 free4096 arc4096'.split()
def panel_path(t):
    return CACHE/f'hist_{t}.pq'
def save(t, z):
    p = panel_path(t)
    tmp = p.with_suffix('.tmp')
    pl.DataFrame({c:z[c] for c in FIELDS}).write_parquet(tmp, compression='lz4')
    tmp.replace(p)

def panel(t):
    df = pl.read_parquet(panel_path(t))
    return {c:df[c].to_numpy() for c in df.columns}
