"""Offline entry point for rel-trial/site-success.

Usage: python /input/submission/run.py
       python /input/submission/run.py --validation-year 2020
"""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TABPFN_DISABLE_TELEMETRY']='1'
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['NUMEXPR_NUM_THREADS']='4'

import argparse
import gc
import multiprocessing as mp
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
from scipy.special import expit, logit

import data
import history
import features
import model
import pharma
import expert
import evidence
import trends
import neighbors
import context
import combine
import median

START=time.monotonic()
QUERY=Path('/input/queries/rel-trial/site-success.parquet')
DEST=Path('/work/predictions/rel-trial/site-success.npy')


def log(*args):
    print(f'[{time.monotonic()-START:.1f}s]',*args,flush=True)


def extra_train(s,z,meds,yr,ids):
    """Extra covariates needed only for the conditional success classifier."""
    t=history.jan(yr)
    q=s.loc[ids]
    m=meds.loc[ids]
    years=np.full(len(q),yr)
    rx=pharma.info_features(q,m,years)
    ef=expert.clinical_features(q,m,years)
    tr=trends.trend_features(s,z,meds,ids,t)
    tx=neighbors.text_features(s,z,ids,t)
    return pd.concat([rx,ef,tr,tx],axis=1).astype('float32')


# Compute the historical training origins in parallel on a copy-on-write
# snapshot. No torch/CUDA work is done before the workers finish.
def init_snapshot(s,z,meds,seed):
    global _snapshot
    _snapshot=s,z,meds,seed


def past(yr):
    s,z,meds,seed=_snapshot
    h=history.snapshot(s,z,yr,seed=seed)
    eligible=h[h.event==1]
    more=extra_train(s,z,meds,yr,eligible.index)
    log('training origin',yr,'eligible studies',len(eligible))
    return h,more


def clinical_block(args):
    q,z,meds,yr=args
    ef=expert.clinical_features(q,meds,np.full(len(q),yr))
    b=evidence.compute(q,z,ef,yr)
    return ef,b


def prep(cutoff,seed):
    year=cutoff.year
    s,links=data.read(cutoff)
    log('studies at cutoff',len(s),'distinct links',len(links))
    z=features.static_features(s,jobs=8)
    log('static study features',z.shape)
    meds=pharma.extract(s)
    now=history.snapshot(s,z,year,all_risk=True,seed=seed)
    ids=now.index
    # Evaluate clinical rules only where a trial can have significant weight.
    large=ids[z.loc[ids].nfac>=3]
    fields=['brief_title','official_title','condition','brief_summaries','enrollment',
            'number_of_arms','source_class','phase','start_date','detailed_descriptions']
    blocks=[(s.loc[chunk,fields],z.loc[chunk],meds.loc[chunk],year)
            for chunk in np.array_split(large.to_numpy(),24)]
    log('building risk sets')
    with mp.get_context('fork').Pool(8,initializer=init_snapshot,initargs=(s,z,meds,seed)) as pool:
        history_rows=pool.map(past,range(history.FIRST,year),chunksize=1)
        blocks=pool.map(clinical_block,blocks,chunksize=1)
    h=pd.concat([u[0] for u in history_rows])
    extra=pd.concat([u[1] for u in history_rows])
    ef=pd.concat([u[0] for u in blocks]);b=pd.concat([u[1] for u in blocks])
    log('context features built',extra.shape)
    # Text classifiers and tf-idf are fitted only on outcomes observed by
    # this date; medication development trends use study starts by this date.
    big=ids[z.loc[ids].nfac>=6]
    rx=pharma.info_features(s.loc[big],meds.loc[big],np.full(len(big),year))
    tr=trends.trend_features(s,z,meds,big,cutoff)
    tx=neighbors.text_features(s,z,big,cutoff)
    ex_now=pd.concat([rx,ef.loc[big],tr,tx],axis=1).astype('float32')
    rule_frame=pd.concat([z.loc[large],ef,b],axis=1)
    log('current study features built',ex_now.shape)
    assert extra.index.is_unique and extra.index.equals(h.index[h.event==1])
    return links,z,h,now,extra,ex_now,rule_frame


def forecast(cutoff,seed):
    np.random.seed(seed)
    random.seed(seed)
    links,z,h,now,extra,ex_now,rule_frame=prep(cutoff,seed)
    gc.collect()
    te=model.assemble(z,now)
    report,primary=model.hazard_factors(z,h,te,seed)
    pred=pd.DataFrame({'h':combine.hazard(report,primary,te)},index=te.index)
    log('estimated reporting hazards')
    # CatBoost backs off to a more broadly applicable model for small studies.
    train=h[h.event==1]
    x=model.assemble(z,train)
    y=train.y
    probs=[]
    for i,depth in enumerate([4,5,6,7]):
        p,_=model.fit_success(x,y,te,depth=depth,it=[150,180,180,200][i],weight=.22,seed=seed+i)
        probs.append(p)
    pred['p']=np.mean(probs,axis=0)
    log('fit small-study ensemble')
    ctx=pd.concat([x,extra],axis=1)
    ids=ex_now.index
    future=pd.concat([te.loc[ids],ex_now],axis=1)
    raw=context.predict(ctx,y,future,seed)
    pred.loc[ids,'p']=expit(raw)
    raw=logit(pred.p.loc[rule_frame.index])
    pred.loc[rule_frame.index,'p']=combine.postprocess(rule_frame,raw)
    assert np.isfinite(pred.to_numpy()).all()
    log('estimated study success')
    # Forecast the entire history-defined population of sites first. The input
    # query file is used solely to select rows of the completed forecast.
    estimates=median.site_forecast(links,pred,seed=seed,draws=4096)
    log('site medians ready')
    return estimates


def predict_rows(estimates,q):
    # If there are no candidate trials the historical marginal median is zero.
    out=estimates.reindex(q.facility_id.to_numpy()).fillna(0.).to_numpy(dtype=np.float64)
    assert out.shape==(len(q),) and np.isfinite(out).all()
    return out


def validation(cutoff):
    if cutoff.year==2020:
        return pd.read_parquet(data.ROOT/'tasks/site-success/val.parquet')
    # Same 365-day window and SQL semantics for other years.
    end=cutoff+data.DY
    assert end<=data.TEST
    trials=data.labels(end)
    trials=trials[trials.end>cutoff]
    fs=data.get('facilities_studies',['nct_id','facility_id','date'])
    fs=fs[fs.date<=end].join(trials.y,on='nct_id',how='inner')
    return fs.groupby('facility_id').y.mean().rename('success_rate').reset_index()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--validation-year',type=int,choices=range(2013,2021),default=None)
    args=ap.parse_args()
    seed=int(os.environ.get('EVALUATION_SEED','0'))
    cutoff=data.TEST if args.validation_year is None else history.jan(args.validation_year)
    log('forecast origin:',cutoff,'seed:',seed)
    estimates=forecast(cutoff,seed)
    if args.validation_year is not None:
        q=validation(cutoff)
        out=predict_rows(estimates,q)
        log('validation year',cutoff.year,'count',len(out),'MAE',abs(out-q.success_rate.to_numpy()).mean())
    else:
        q=pd.read_parquet(QUERY,columns=['facility_id'])
        out=predict_rows(estimates,q)
        DEST.parent.mkdir(parents=True,exist_ok=True)
        np.save(DEST,out)


if __name__=='__main__':
    main()
