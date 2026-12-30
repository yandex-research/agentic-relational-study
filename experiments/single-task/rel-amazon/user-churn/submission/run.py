"""Offline training and inference for rel-amazon/user-churn."""
import os
os.environ['POLARS_MAX_THREADS']='12'
os.environ['OMP_NUM_THREADS']='12'
os.environ['MKL_NUM_THREADS']='6'
os.environ['OPENBLAS_NUM_THREADS']='4'

import argparse
import gc
import time
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
import torch
from data import DATA,VAL,TEST,PERIOD,init,asdate
from features import Extractor,Sample,TrainingCache
from learner import Model,Normalizer,Followup,fit_model,predict

SEED=int(os.getenv('EVALUATION_SEED','0'))
QUERY=Path('/input/queries/rel-amazon/user-churn.parquet')
PRED=Path('/work/predictions/rel-amazon/user-churn.npy')


def training_plan(end):
    # Each entry specifies training dates, then weights and model settings.
    # The latest complete quarter uses the RelBench validation date in the
    # final fit. More recent dates only contribute partial follow-up.
    base=VAL if end==TEST else end-PERIOD
    grid=[base-30*j for j in range(16)] + [end-k for k in (61,31,14)]
    extended=[base-30*j for j in range(20)] + [end-k for k in (61,31,14,76,46,22)]
    return [
        (grid,[
            (1.,Model(seed=0,kernel='timeline',bags=0,epochs=6,drop=.25,nlast=3)),
            (1.,Model(seed=1,kernel='timeline',bins=7,norm='bn',drop=.23)),
            (1.,Model(seed=3,kernel='timeline',drop=.15)),
        ]),
        (extended,[
            (1.,Model(seed=0,kernel='activity',bags=0,epochs=6,drop=.25,nlast=3)),
            (1.,Model(seed=1,kernel='activity',bins=7,norm='bn',drop=.23)),
            (1.,Model(seed=3,kernel='activity',drop=.15)),
        ]),
    ]


def train_group(extractor,dates,models,seed,cache=None):
    data=Sample(extractor,{m.kernel for _,m in models},dates=dates,cache=cache)
    torch.manual_seed(seed)
    norm=Normalizer(data.x)
    follow=Followup(data,extractor.db,extractor.end,extractor.offsets)
    fitted=[]
    for weight,cfg in models:
        states=fit_model(cfg,data,follow,seed)
        fitted.append((weight,cfg,states))
    return data.names,norm,fitted


def inference(extractor,query,groups,labels=None):
    kernels={cfg.kernel for _,_,models in groups for _,cfg,_ in models}
    sample=Sample(extractor,kernels,query=query)
    raw=sample.x
    out=np.zeros(len(query),dtype=np.float64)
    total=0.
    for names,norm,models in groups:
        assert names==sample.names
        sample.x=raw.clone()
        norm.apply(sample.x)
        for weight,cfg,states in models:
            logits=predict(cfg,states,sample)
            if labels is not None:
                from sklearn.metrics import roc_auc_score
                print('Model validation AUROC',roc_auc_score(labels,logits),flush=True)
            out+=weight*logits
            total+=weight
    prob=1./(1.+np.exp(-np.clip(out/total,-35.,35.)))
    assert np.isfinite(prob).all() and prob.shape==(len(query),)
    return prob


def main(validate=False):
    start=time.time()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=True
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    end=VAL if validate else TEST
    print('Seed',SEED,'cutoff',asdate(end),'device',torch.cuda.get_device_name(),flush=True)
    with tempfile.TemporaryDirectory(dir='/work') as tmp:
        extractor=Extractor(init(end),Path(tmp))
        assert extractor.end==end
        groups=[]
        plan=training_plan(end)
        cache=TrainingCache(Path(tmp),plan)
        for dates,models in plan:
            groups.append(train_group(extractor,dates,models,SEED,cache))
            gc.collect()
            torch.cuda.empty_cache()
            print('Group finished after',round(time.time()-start,1),'s',flush=True)

        # Open the queries only after every model and transform is fitted.
        if validate:
            table=pl.read_parquet(DATA/'tasks/user-churn/val.parquet')
            labels=table['churn'].to_numpy()
            query=table.drop('churn')
        else:
            labels=None
            query=pl.read_parquet(QUERY)
        probabilities=inference(extractor,query,groups,labels)
    print('Finished in',round(time.time()-start,1),'s; peak allocation',
          round(torch.cuda.max_memory_allocated()/2**30,1),'GiB',flush=True)
    if validate:
        from sklearn.metrics import roc_auc_score
        print('Validation AUROC:',roc_auc_score(labels,probabilities),flush=True)
    else:
        PRED.parent.mkdir(parents=True,exist_ok=True)
        np.save(PRED,probabilities)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--validate',action='store_true',help='Use the October 2015 snapshot instead of the final fit.')
    main(parser.parse_args().validate)
