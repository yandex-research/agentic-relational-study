"""Read the RelBench snapshot, and reproduce the success indicator at study level."""
from pathlib import Path
import pandas as pd

ROOT = Path('/input/relbench/rel-trial')
TEST = pd.Timestamp('2021-01-01')
DY = pd.Timedelta(days=365)


def get(tbl, columns=None):
    z = pd.read_parquet(ROOT / 'db' / (tbl + '.parquet'), columns=columns)
    for c in z.select_dtypes(include=['Int64']):
        if not z[c].hasnans:
            z[c] = z[c].astype('int64')
    return z


def labels(cut):
    # Primary analyses with interpretable p-values. All must be significant.
    oa = get('outcome_analyses', ['nct_id','p_value','p_value_modifier','outcome_id','date'])
    o = get('outcomes', ['nct_id','id','outcome_type','date'])
    oa, o = oa[oa.date <= cut], o[o.date <= cut]
    x = oa[oa.outcome_id.isin(o.loc[o.outcome_type == 'Primary','id']) &
           oa.p_value_modifier.ne('>') & oa.p_value.between(0, 1)]
    y = x.groupby('nct_id').agg(end=('date','max'), n=('date','size'), p=('p_value','max'))
    y['y'] = (y.p < .05).astype(float)
    # A study with *any* known end data is no longer at risk.
    dates = [o[['nct_id','date']], oa[['nct_id','date']]]
    for name in ['reported_event_totals', 'drop_withdrawals']:
        d = get(name, ['nct_id','date'])
        dates.append(d[d.date <= cut])
    report = pd.concat(dates).groupby('nct_id').date.min().rename('report')
    return report.to_frame().join(y)


def read(cut=TEST):
    s = get('studies').set_index('nct_id')
    s = s[s.start_date <= cut].sort_index()
    fs = get('facilities_studies', ['facility_id','nct_id','date'])
    fs = fs[fs.date <= cut]
    # Retain multiplicity: the rate in the SQL is per facility-study link,
    # and many studies have several links to the same named institution.
    links = fs.groupby(['nct_id', 'facility_id'], sort=False, as_index=False).size().rename(columns={'size':'cnt'})
    fg = links.groupby('nct_id').cnt
    s = s.join(fg.agg(nfac='sum', nu='size', max_rep='max')).fillna({'nfac':0, 'nu':0, 'max_rep':0})
    for tbl in ['designs','eligibilities']:
        df = get(tbl)
        s = s.join(df[df.date<=cut].set_index('nct_id').drop(columns=['date','id']))
    for tbl in ['condition', 'intervention']:
        df = get(tbl+'s_studies')
        df = df[df.date<=cut].merge(get(tbl+'s'),on=tbl+'_id')
        s[tbl] = df.groupby('nct_id').mesh_term.agg(lambda x:'; '.join(sorted(set(x.dropna())))).reindex(s.index).fillna('')
    sp = get('sponsors_studies')
    sp = sp[sp.date<=cut].merge(get('sponsors'), on='sponsor_id')
    s['nsponsor'] = sp.groupby('nct_id').size()
    s['nindustry'] = sp.agency_class.eq('INDUSTRY').groupby(sp.nct_id).sum()
    s['nnih'] = sp.agency_class.eq('NIH').groupby(sp.nct_id).sum()
    fac = get('facilities', ['facility_id','country','name','state']).set_index('facility_id')
    fg = fs.join(fac, on='facility_id')
    fg['US'] = fg.country.eq('United States')
    fg['Japan'] = fg.country.eq('Japan')
    fg['Asia'] = fg.country.isin(['China','Korea, Republic of','Japan','India','Taiwan'])
    fg['Eur'] = fg.country.isin(['Germany','France','Italy','Spain','United Kingdom','Belgium'])
    fg['name_len'] = fg.name.str.len()
    fg['generic'] = fg.name.str.contains(r'\b(?:site|research|investigator|investigative|study|location)\b', case=False, na=False)
    s = s.join(fg.groupby('nct_id').agg(ncountries=('country','nunique'), nstates=('state','nunique'),
                  pctUS=('US','mean'), anyUS=('US','max'), pctJapan=('Japan','mean'), pctAsia=('Asia','mean'),
                  pctEur=('Eur','mean'), avnamelen=('name_len','mean'), genericfac=('generic','mean')))
    return s.join(labels(cut)), links
