"""Data processing and fitting. All cutoffs measured from 2015-04-25 midnight."""
import gc
import time
import numpy as np
import pandas as pd
from polars import col as C
import torch
from scipy.special import expit
import events
import features
import details
import more
import content
import opportunity
import temporal
import rankers


def snapshots(frames,end):
    words,meta=content.text_matrix()
    start=time.time()
    store={}
    for t in range(1,end+1):
        s=frames['sr'].filter(C('d')<t)
        z=features.at_time(frames,t)
        v=frames['visits']
        title=content.summarized(v,s,meta,t)
        interests=content.by_user(words,v,t,len(z))
        text=content.text_other(interests,s,t,z).join(title).fillna(0)
        sets={'base':z, 'opportunity':opportunity.features(s,t,z),
              'details':details.extras(frames,t,z), 'more':more.more(frames,t,z), 'text':text}
        if t==1:
            blocks={k:list(d.columns) for k,d in sets.items()}
        f=pd.concat(sets.values(),axis=1).astype('float32')
        assert f.columns.is_unique and f.index.is_unique and np.isfinite(f.values).all()
        assert np.array_equal(f.index.values,np.arange(len(f)))
        store[t]=f
        if t%4==0 or t==end:
            print('history',t,'days:',f.shape,'elapsed',round(time.time()-start,1),'s',flush=True)
    return store, blocks


def fit(end,seed):
    start=time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    db=events.load_db(end)
    inputs=opportunity.impression_features(db)
    frames=events.event_frames(db)
    db.close()
    opp=opportunity.opportunities(inputs,end,nfold=3,seed=seed,verbose=True)
    frames=opportunity.add_opps(frames,opp)
    del inputs,opp
    gc.collect()
    store,blocks=snapshots(frames,end)
    s=frames['sr']
    # Previously active users at a *past* cutoff, not the current query pool.
    # These are examples whose following two days are fully within the frozen DB.
    ref_ids=rankers.label_set(s,end-2,end).index.to_numpy(dtype='int64')
    outputs=pd.concat([store[end][['s','v']],store[end-2].loc[ref_ids,['s','v']]],ignore_index=True)
    outputs['ref']=np.arange(len(outputs))>=len(store[end])
    seq=temporal.temporal_ensemble(store,frames,end,ref_ids,seed+10000)
    torch.cuda.empty_cache()
    tab=rankers.tabular_ensemble(store,s,end,ref_ids,blocks,seed)
    print('Elapsed for fitting',round(time.time()-start,1),'s',flush=True)
    return pd.concat([outputs,seq,tab],axis=1)


def raw_scores(v):
    # Blend within each subgroup, leaving the between-group intercepts free.
    main=.44*v.all_cb+.30*v.all_ridge+.26*v.all_mlp
    warm=.55*v.warm_cb+.20*v.warm_ridge+.25*v.warm_mlp
    active=.46*v.active_cb+.34*v.active_ridge+.20*v.active_mlp
    seq=.3*v.days+.24*v.lite+.26*v.full+.2*v.core
    return {
        'warm':.08*main+.22*warm+.43*active+.27*seq,
        'views':.65*main+.20*v.view+.15*v.cold,
        'cold':v.cold,
    }


def scores(v, shifted=True):
    # All normalizations are on earlier labeled examples (the reference rows).
    # This avoids using even the *distribution* of the queries.
    raw=raw_scores(v)
    groups={'warm':v.s>0,'views':(v.s==0)&(v.v>0),'cold':(v.s==0)&(v.v==0)}
    if shifted:
        priors={'warm':.020, 'views':.0125, 'cold':.0092}
    else:
        priors={'warm':.046, 'views':.029, 'cold':.031}
    temperature={'warm':1.26,'views':1.18,'cold':1.36}
    result=np.zeros(len(v),dtype=np.float64)
    for k,g in groups.items():
        logits=raw[k].to_numpy(dtype=float)*temperature[k]
        ref=logits[(g&v.ref).values]
        # Offset to the assumed prior on the reference activities.
        assert np.isfinite(ref).all() and len(ref)>0
        lo,hi=-40.,40.
        for _ in range(45):
            mid=(lo+hi)/2
            if expit(ref+mid).mean()<priors[k]:lo=mid
            else:hi=mid
        result[g]=expit(logits[g]+(lo+hi)/2)
    return result[~v.ref.values]
