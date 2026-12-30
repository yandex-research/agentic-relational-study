"""History-based features from the trial registry and results tables.

For every example, use the example's own prediction date when looking up
previous results. A separate set of features uses the registry of started
studies (not just the labeled studies) to describe sponsors and cohorts.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import data


def history_table(through):
    out=data.table('outcomes',['id','nct_id','outcome_type','date'],through)
    oa=data.table('outcome_analyses',['nct_id','outcome_id','p_value','p_value_modifier','date'],through)
    oa=oa[oa.p_value.between(0,1)&(oa.p_value_modifier!='>')].copy()
    oa['primary']=oa.outcome_id.isin(out.id[out.outcome_type.eq('Primary')])
    oa['positive']=(oa.p_value<=.05).astype(float)
    oa['strong']=(oa.p_value<=.001).astype(float)
    # All rows for each study have its completion date.
    res=out.groupby('nct_id').agg(end=('date','max'),nendpoints=('id','size'))
    res['nprimary']=out.outcome_type.eq('Primary').groupby(out.nct_id).sum()
    res['any']=oa.groupby('nct_id').positive.max()
    res['sec']=oa.loc[~oa.primary].groupby('nct_id').positive.max()
    res['sec_rate']=oa.loc[~oa.primary].groupby('nct_id').positive.mean()
    pp=oa[oa.primary].groupby('nct_id').agg(y=('positive','max'),frac=('positive','mean'),strong=('strong','max'),strongfrac=('strong','mean'),pv=('p_value','min'),np=('p_value','size'))
    return res.join(pp)


def registry(db, d, res):
    """Measure sponsor experience, selectivity and activity by indication.

    Denominators are from all applicable registrations, including studies
    that never reported p-values. Condition matches can occur after launch
    but never after the prediction date.
    """
    a = db.st
    ii = a.index
    own = a.groupby('source').indices
    first = a.start_date.to_numpy()
    result = res.reindex(ii)
    end, y = result.end.to_numpy(), result.y.to_numpy()
    phase = a.phase.fillna('No phase').replace({'Early Phase 1': 'Phase 1'}).to_numpy()
    enr = a.enrollment.fillna(0).to_numpy()
    rnd = db.de.reindex(ii).allocation.eq('Randomized').to_numpy()
    us = ii.isin(db.facility.nct_id[db.facility.country == 'United States'])
    co = db.condition.groupby('nct_id').condition_id.agg(set).reindex(ii).to_list()
    co = [v if isinstance(v, set) else set() for v in co]
    feats = []
    for t, j, name in zip(d.timestamp.to_numpy(), ii.get_indexer(d.index), d.source):
        rows = own[name]
        r = rows[(first[rows] <= t) & (rows != j)]
        days = (t - first[r]) / np.timedelta64(1, 'D')
        diff = (first[r] - first[j]) / np.timedelta64(1, 'D')
        has_results = end[r] <= t
        has_p = has_results & ~np.isnan(y[r])
        mature = (days > 730) & (days < 3650) & (phase[r] != 'Phase 1') & rnd[r]
        same = has_p & (phase[r] == phase[j])
        cond = np.fromiter((not co[j].isdisjoint(co[k]) for k in r), dtype=bool, count=len(r))
        n = len(r)
        feats.append(dict(
            src_nall=n, src_nvalid=(days < 1825).sum(), src_nbefore=(diff < 0).sum(),
            src_ncondition=cond.sum(), src_naftercond=((diff > 0) & cond).sum(),
            src_nnearcond=((np.abs(diff) < 180) & cond).sum(),
            src_nresults=has_results.sum(), src_en_pre=enr[r][diff < 0].sum(),
            src_success_phase=(y[r][same].sum() + .625*6)/(same.sum()+6),
            src_prop_res_rnd=((mature & has_results).sum()+1)/(mature.sum()+4),
            src_prop_ana_rnd=((mature & has_p).sum()+1)/((mature & has_results).sum()+4),
            src_rate=((days < 365).sum()+2)/((days < 1825).sum()+10),
            src_age=days.max(initial=0),
            src_enrel=(enr[j]+1)/(enr[r].max(initial=0)+25),
            src_prop_us=us[r].sum()/(n+1), src_cond_frac=cond.sum()/(n+1),
        ))
    return pd.DataFrame(feats, index=d.index).astype('float32')


def incidence(links,ids,key):
    # Binary overlap. The column index here is just an entity ID, not
    # a function of what other examples are being predicted.
    row=links.nct_id.values; col=links[key+'_id'].values
    x=csr_matrix((np.ones(len(row),dtype='float32'),(row,col)),shape=(max(row.max(),ids.max())+1,col.max()+1))
    x.data[:]=1
    return x[ids]


