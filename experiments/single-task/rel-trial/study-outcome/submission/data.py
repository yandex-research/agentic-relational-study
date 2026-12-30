"""RelBench rel-trial, including the construction of extra historical examples."""
from pathlib import Path
import pandas as pd

PATH = Path('/input/relbench/rel-trial')
TASK = PATH / 'tasks' / 'study-outcome'
TTEST = pd.Timestamp('2021-01-01')
TVAL = pd.Timestamp('2020-01-01')
WINDOW = pd.Timedelta(days=365)


def table(name, cols=None, through=None):
    filt = None
    if through is not None:
        filt = [('start_date' if name == 'studies' else 'date', '<=', through)]
    return pd.read_parquet(PATH / 'db' / (name + '.parquet'), columns=cols, filters=filt)


def labels(through, query=None, extra=True):
    """Use all historical valid primary analyses. Include trials too short to
    appear at the prediction origins on the original one-year grid. For these
    use a prediction origin at the start of the study and end their
    training window at their recorded completion (at most 365 days).
    All analyses have the same timestamp for the study in rel-trial,
    so the target is known at that time.
    """
    parts = ['train'] if through < TVAL + WINDOW else ['train', 'val']
    labels = pd.concat([pd.read_parquet(TASK / (s + '.parquet')) for s in parts])
    labels = labels[labels.timestamp + WINDOW <= through].set_index('nct_id').sort_values(['timestamp', 'nct_id'])
    labels['extra'] = 0
    if extra:
        oa = table('outcome_analyses', ['nct_id','outcome_id','p_value','p_value_modifier','date'],through)
        pri = table('outcomes', ['id','outcome_type'],through)
        mask = oa.outcome_id.isin(pri.loc[pri.outcome_type == 'Primary', 'id']) & oa.p_value.between(0,1) & (oa.p_value_modifier!='>')
        a = oa[mask].groupby('nct_id').agg({'p_value':'min','date':'max'})
        start = table('studies', ['nct_id','start_date'],through).set_index('nct_id').start_date
        a['timestamp'] = start.reindex(a.index)
        a = a.loc[~a.index.isin(labels.index) & (a.timestamp < a.date) & (a.date <= a.timestamp + WINDOW) & (a.date <= through)]
        a['outcome'] = (a.p_value<=0.05).astype(float)
        a['extra'] = 1
        labels = pd.concat([labels,a[labels.columns]])
    labels['outcome'] = labels.outcome.astype(float)
    if query is not None:
        pred = query[['nct_id','timestamp']].copy().set_index('nct_id')
        assert (pred.timestamp == through).all()
        labels = pd.concat([labels,pred])
    return labels


class Database:
    """Freeze tables at a historical cutoff. nct_id is only a key."""
    def __init__(self, through):
        self.through = through
        self.st = table('studies', through=through).set_index('nct_id').sort_index()
        self.de = table('designs',through=through).set_index('nct_id').drop(columns=['id','date'])
        self.el = table('eligibilities',through=through).set_index('nct_id').drop(columns=['id','date'])
        for name in ['intervention','condition','sponsor','facility']:
            tbl = name[:-1] + 'ies' if name == 'facility' else name+'s'
            links = table(tbl + '_studies',through=through).drop(columns=['id'])
            info = table(tbl)
            setattr(self, name,links.merge(info,on=name+'_id',how='left'))

    def examples(self, labels):
        data = self.st.join(self.de).join(self.el).reindex(labels.index).copy()
        data['timestamp'] = labels.timestamp
        data['age'] = ((data.timestamp - data.start_date).dt.days / 365.25).to_numpy()
        assert data.age.ge(0).all()
        return data
