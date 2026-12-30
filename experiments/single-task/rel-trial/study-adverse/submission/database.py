"""Local Rel-Trial extraction. The only post-start table used is for historical targets."""
from pathlib import Path
import pandas as pd

ROOT = Path('/input/relbench/rel-trial')
TEST_DATE = pd.Timestamp('2021-01-01')


def db(name):
    return pd.read_parquet(ROOT / 'db' / (name + '.parquet'))


def historical(cutoff):
    # All results for a trial have the same timestamp; there's only one
    # completion. Include short trials missed by the annual sampling grid.
    r = db('reported_event_totals')
    r = r.loc[r.date <= cutoff]
    g = r.groupby(['nct_id', 'event_type']).subjects_affected.sum(min_count=1).unstack()
    g['y'] = g[['serious','deaths']].sum(axis=1, min_count=1)
    g['risk'] = r[r.event_type=='serious'].groupby('nct_id').subjects_at_risk.sum(min_count=1)
    g['completion'] = r.groupby('nct_id').date.max()
    g = g.loc[g.y.notna()].copy()
    # Recreate the historical grid, including the leap year alignment.
    origin = pd.Timestamp('2020-01-01')
    period = ((g.completion - origin).dt.days - 1) // 365
    g['timestamp'] = origin + pd.to_timedelta(period * 365, unit='D')
    g.index = g.index.astype('int64')
    g.index.name = 'nct_id'
    return g.sort_index()


def get_metadata(timestamps, cutoff):
    """One row per trial. All the joins below are start-date tables and
    static entity attributes. Do not aggregate *between* query trials."""
    ids = timestamps.index
    s = db('studies').set_index('nct_id').loc[ids].copy()
    assert (s.start_date <= cutoff).all()
    s.index = ids
    s['timestamp'] = timestamps
    s['enrollment'] = s.enrollment.fillna(1).clip(lower=1)
    for key in ['eligibilities', 'designs']:
        d = db(key)
        d = d[d.nct_id.isin(ids) & (d.date <= cutoff)].set_index('nct_id')
        s = s.join(d.drop(columns=['id', 'date']))
    for name in ['condition', 'intervention', 'sponsor', 'facility']:
        table = name + 's' if name != 'facility' else 'facilities'
        d = db(table+'_studies')
        key = name + '_id'
        d = d[d.nct_id.isin(ids) & (d.date <= cutoff)].set_index('nct_id')
        d = d.join(db(table).set_index(key), on=key)
        g = d.groupby(level=0)
        s['num_'+name] = g.size().reindex(ids, fill_value=0)
        if name in ['condition', 'intervention']:
            s[name] = g.mesh_term.agg(' | '.join).reindex(ids, fill_value='')
        elif name == 'sponsor':
            s['sponsor'] = g.name.agg(' | '.join).reindex(ids, fill_value='')
            s['agencies'] = g.agency_class.agg(' | '.join).reindex(ids, fill_value='')
        else:
            s['unique_facilities'] = g.facility_id.nunique().reindex(ids, fill_value=0)
            s['countries'] = g.country.nunique().reindex(ids, fill_value=0)
            s['cities'] = g.city.nunique().reindex(ids, fill_value=0)
            s['us_sites'] = (d.country=='United States').groupby(level=0).sum().reindex(ids, fill_value=0)
            s['site_locations'] = g.country.agg(lambda x: '|'.join(sorted(set(x.dropna())))).reindex(ids, fill_value='')
            s['sites'] = g.facility_id.agg(lambda x: ' '.join(map(str,sorted(set(x))))).reindex(ids, fill_value='')
    assert (s.index == ids).all()
    s.index=ids
    return s


def build(queries, cutoff):
    g = historical(cutoff)
    q = queries[['nct_id','timestamp']].drop_duplicates('nct_id').set_index('nct_id')
    q.index = q.index.astype('int64')
    assert (q.timestamp == cutoff).all()
    timestamps = pd.concat([g.timestamp, q.timestamp])
    x = get_metadata(timestamps, cutoff)
    # The additional examples are generally short studies that started
    # and finished between two grid points. Use their start as origin.
    x['timestamp'] = x.timestamp.where(x.timestamp>=x.start_date, x.start_date)
    assert x.index.is_unique and x.index[:len(g)].equals(g.index)
    return x, g
