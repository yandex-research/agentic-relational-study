"""CatBoost and TabPFN residual learners. All fits use history rows only."""
import gc
import numpy as np
import catboost as cb
from denoise import soft
import groups as g


def catboost_predict(tr,score,seed):
    all_cols=[k for k in tr.columns if not k.startswith('y_') and k!='AdID']
    assert all(c in score for c in all_cols)
    t,w=soft(tr)
    base=tr.pre.to_numpy()
    r=np.log(t/base)
    cnt=0
    preds=[]
    weights=[]
    # Fractional-label robust and squared loss, some extra emphasis on
    # the high-CTR tail, and a small conventional supervised component.
    configs=[
        ('huber',6,320,.078,3,.44),
        ('soft',6,175,.078,2,.30),
        ('tail',6,220,.060,1,.16),
        ('direct',5,115,.070,2,.10),
    ]
    for feats,scale in [(all_cols,.68),(g.full,.32)]:
        q=score[feats]
        for kind,depth,it,lr,n_seeds,weight in configs:
            loss='RMSE'
            args={}
            if kind=='direct':
                sel=(tr.y_click>0).values
                y=np.log(tr.y_ctr.to_numpy()[sel]/base[sel])
                wt=np.ones(len(y))
            else:
                sel=slice(None)
                y=r
                wt=w if kind!='tail' else w*(base/.03)**.6
                if kind=='huber':
                    loss='Huber:delta=0.6'
                    args['leaf_estimation_method']='Gradient'
            ds=cb.Pool(tr.loc[sel,feats],label=y,weight=wt/np.mean(wt),thread_count=9)
            for j in range(n_seeds):
                model=cb.CatBoostRegressor(loss_function=loss,iterations=it,depth=depth,
                    learning_rate=lr,allow_writing_files=False,verbose=False,thread_count=9,
                    random_seed=seed+10+cnt,rsm=.4 if j%2==0 else .65,**args)
                model.fit(ds)
                preds.append(model.predict(q,thread_count=8))
                weights.append(weight*scale/n_seeds)
                cnt+=1
    return score.pre.to_numpy()*np.exp(np.average(preds,axis=0,weights=weights))


def tabpfn_predict(tr,score,seed):
    import torch
    from tabpfn import TabPFNRegressor
    path='/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors'
    y,w=soft(tr)
    rng=np.random.default_rng(seed)
    direct=(tr.y_click>0).to_numpy()
    preds=[]
    weights=[]
    sets=[
        # features, soft targets?, predict residual?, estimators, repeats, weight
        (g.broad+g.intensity+g.opset[:10], True, True, 3, 5, .28),
        (g.sel_ad+g.small_int, True, True, 3, 5, .22),
        (g.simple, False, True, 5, 1, .14),
        (g.simple, False, False, 5, 1, .10),
        (g.sm2, False, True, 5, 1, .10),
        (g.sel_ad+g.small_int, False, True, 5, 1, .16),
    ]
    cnt=0
    for cols,is_soft,residual,n_estimators,reps,weight in sets:
        for _ in range(reps):
            # Importance resampling to get a context of approximately the
            # same size as the observed positive-click training population.
            sel=(rng.random(len(tr))<w) if is_soft else direct
            target=y[sel] if is_soft else tr.y_ctr.to_numpy()[sel]
            if residual:
                target=target/tr.pre.to_numpy()[sel]
            model=TabPFNRegressor(n_estimators=n_estimators,model_path=path,
                device='cuda',ignore_pretraining_limits=True,fit_mode='fit_preprocessors',
                inference_precision=torch.bfloat16,random_state=seed+cnt)
            model.fit(tr.loc[sel,cols],np.log(target))
            # Score the whole, fixed context-ad catalogue in AdID order.
            p=model.predict(score[cols],output_type='main')
            val=.6*p['median']+.4*p['mean']
            if residual:
                val=val+np.log(score.pre.to_numpy())
            preds.append(val)
            weights.append(weight/reps)
            del model
            gc.collect()
            cnt+=1
    return np.exp(np.average(preds,axis=0,weights=weights))
