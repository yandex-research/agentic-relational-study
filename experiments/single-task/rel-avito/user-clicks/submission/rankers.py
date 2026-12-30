"""Fit multiple low-complexity predictors of click propensity.

Training and output rows here are entirely from the database, not the query file.
All combinations are in log-probability or log-odds space; the final within-group
intercepts are determined separately in pipeline.py.
"""
import time
import numpy as np
import pandas as pd
from polars import col as C
import torch
from scipy.special import logit
from scipy.optimize import minimize
from catboost import CatBoostClassifier
import neural


def label_set(s, start, end):
    """Use (start, min(start+4,end)] as in the task definition.

    Also record the initial day and how far into the searches the clicks were.
    These permit giving less weight to clicks late in a flurry of searches.
    """
    length = min(end-start, 4)
    f = s.filter(C('d').is_between(start,start+length-1)).select('u','d','t','y')
    f = f.with_columns((C('d')-start+1).alias('r'),C('y').fill_null(0))
    f = f.with_columns(C('y').cum_sum().over('u').alias('cs'),
                       C('t').cum_count().over('u').alias('idx'))
    return (f.group_by('u').agg(
        C('r').min().alias('first_day'), C('idx').max().alias('target_n'),
        C('y').sum().alias('target_y'),
        C('idx').filter(C('cs')>=1).min().fill_null(0).alias('rank1'),
        C('idx').filter(C('cs')>=2).min().fill_null(0).alias('rank2'),
        C('y').filter(C('r')==1).sum().alias('day1'))
        .sort('u').to_pandas().set_index('u'))


def targets(a):
    y = a.target_y.to_numpy(dtype=float)
    one = (y >= 1).astype(float)
    two = (y >= 2).astype(float)
    four = np.minimum(y,4)/4
    mix = .54*two + .28*one + .18*four
    d1 = a.day1.to_numpy()
    early = .64*(d1>1) + .36*(d1>0)
    # Smooth right-censoring augmentation: earlier clicks are more likely
    # to be retained if logging ends at a random search in the window.
    retain1 = 1. - .8*a.rank1.values/a.target_n.values
    retain2 = 1. - .8*a.rank2.values/a.target_n.values
    soft = .60*two*retain2 + .32*one*retain1 + .08*four
    return {'mix':mix, 'any':one, 'two':two, 'early':early,
            'soft':.50*mix+.35*soft+.15*early}


def log_ridge(z, y, x, penalty):
    """L2 penalized logistic regression on a fractional target."""
    obs = torch.as_tensor(y,device=z.device,dtype=torch.float32)
    scale = obs.sum()

    def obj(w):
        w = torch.as_tensor(w,device=z.device,dtype=torch.float32)
        linear = z@w[1:] + w[0]
        loss = (torch.nn.functional.softplus(linear) - obs*linear).sum()/scale
        loss = loss + penalty*w[1:].square().sum()/2
        dif = (linear.sigmoid()-obs)/scale
        grad = z.T@dif + penalty*w[1:]
        res = torch.cat([loss.reshape(1),dif.sum().reshape(1),grad]).cpu().numpy().astype('float64')
        return res[0], res[1:]

    w0 = np.zeros(z.size(1)+1)
    w0[0] = logit(y.mean())
    fit = minimize(obj,w0,jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-8})
    coef = torch.as_tensor(fit.x,device=x.device,dtype=x.dtype)
    return torch.nn.functional.logsigmoid(x@coef[1:] + coef[0]).cpu().numpy()


def log_cat(train, y, out, seed, depth, it, l2=6, rsm=.2):
    model = CatBoostClassifier(
        loss_function='CrossEntropy',iterations=it,depth=depth,learning_rate=.08,
        l2_leaf_reg=l2,rsm=rsm,random_seed=seed,thread_count=10,
        allow_writing_files=False, verbose=False)
    model.fit(train, y)
    return np.log(np.maximum(1.e-7,model.predict_proba(out,thread_count=10)[:,1]))


def cold_estimate(train, a, out):
    """Hierarchically shrink the UserInfo-level signal toward the overall mean.

    The any-click event is less noisy than the task label, especially for
    high-cardinality user-agent identifiers. Pool across all histories here.
    """
    y = a.target_y.to_numpy(dtype=float)
    y1 = (y>0).astype(float)
    ym = .55*y1+.30*(y>1)+.15*np.log1p(y)

    def relative(k,target,prior):
        z = train[k].to_numpy(dtype=int)
        x = out[k].to_numpy(dtype=int)
        n = max(z.max(),x.max())+1
        count = np.bincount(z,minlength=n)
        total = np.bincount(z,weights=target,minlength=n)
        return np.log((total/target.mean()+prior)/(count+prior))[x]

    return (.8*relative('agent',y1,2200) + .55*relative('family',ym,3500)
            + .5*relative('pc',ym,2500) + .3*relative('os',ym,3100))


def view_estimate(z, a, x, seed):
    # Some people have interacted with listings, but have no search history.
    use = ((z.s==0)&(z.v>0)).values
    cols = [k for k in z.columns if k.startswith(('v','co_','focus_v','focus_ad',
            'seg_','p','time_v','spd_v','freq_','tex_')) or k in ['commonfam','commonos']]
    tr = z.loc[use,cols]
    dest = x[cols]
    cols = tr.columns[tr.nunique()>1]
    tr, dest = tr[cols], dest[cols]
    y = a.target_y.values[use]
    mix = .45*(y>1) + .38*(y>0) + .17*np.minimum(1,y/4.)
    trees = np.mean([log_cat(tr,mix,dest,seed+i,4,95,l2=6,rsm=.4) for i in range(6)],axis=0)
    z1,x1 = neural.transform(tr,dest)
    ridge = log_ridge(torch.tensor(z1,device='cuda'),mix,torch.tensor(x1,device='cuda'),1.)
    return .7*trees+.3*ridge


def tabular(train, a, out, mode, seed, blocks):
    all_y = targets(a)
    # Vary feature breadth for decorrelation. No arbitrary user identifier is used.
    light = blocks['base'] + blocks['opportunity']
    rich = light + blocks['details']
    wide = rich + blocks['more'] + blocks['text']
    active = mode=='active'
    y0 = all_y['mix']
    specs = [
        ('mix',4,180,wide),('mix',5,175,rich),('any',5,175,rich),
        ('mix',5,160,wide),('two',4,145,light),('mix',4,215,rich)]
    if mode=='warm':
        specs += [('soft',4,180,wide),('soft',5,190,rich),('two',5,160,rich),
                  ('any',4,210,wide),('mix',6,145,light)]
    elif active:
        specs += [('mix',5,190,wide),('soft',5,155,rich),('mix',6,145,rich)]
    cat = []
    for i,(target,depth,steps,cols) in enumerate(specs):
        cat.append(log_cat(train[cols],all_y[target],out[cols],seed+i,depth,steps,
                           rsm=.22 if len(cols)<750 else .16))
    cb_pred = np.mean(cat,axis=0)

    glm, mlp = [],[]
    ty, task_weights = neural.get_targets(a)
    for j, cols in enumerate([rich,wide]):
        z,x = neural.transform(train[cols],out[cols])
        z, x = torch.tensor(z,device='cuda'),torch.tensor(x,device='cuda')
        for pen in (.23,.75):
            glm.append(log_ridge(z,y0,x,pen))
        if not active:
            glm.append(log_ridge(z,all_y['soft'],x,.4))
        for k in range(5):
            result = neural.train_mlp(z,x,ty,task_weights,seed=seed+100+j*10+k,
                epochs=(3,5) if mode=='all' else (4,6),
                ldrop=.21 if k%2 else .16,drop=.48,bn=(k%2==0))
            for pred in result.values():
                mlp.append(pred@np.array([.50,.30,.20]))
    return {'cb':cb_pred,'ridge':np.mean(glm,axis=0),'mlp':np.mean(mlp,axis=0)}


def tabular_ensemble(store, s, end, ref_ids, blocks, seed):
    # Score the database independently of the query file; include a set of
    # historical examples to use as an intercept reference for each model.
    out = pd.concat([store[end],store[end-2].loc[ref_ids]])
    all_labels = {i:label_set(s,i,end) for i in range(1,end)}
    result = {}
    for j,mode in enumerate(('all','warm','active')):
        start = time.time()
        xs, ys = [],[]
        for i,a in all_labels.items():
            if mode=='active':
                # Give each active day one opportunity to contribute a training
                # example; use shorter horizons near the history boundary.
                a = a.loc[a.first_day==1]
            elif i+4>end:
                continue
            x = store[i].loc[a.index]
            if mode!='all':
                has_search = x.s.values>0
                x = x.loc[has_search]
                a = a.loc[has_search]
            xs.append(x)
            ys.append(a)
        z, a = pd.concat(xs), pd.concat(ys)
        del xs,ys
        assert np.array_equal(a.index.values,z.index.values)
        print(mode,z.shape,'clicking labels',int((a.target_y>1).sum()),flush=True)
        if mode=='all':
            result['cold'] = cold_estimate(z,a,out)
            result['view'] = view_estimate(z,a,out,seed+720)
        preds = tabular(z,a,out,mode,seed+1000*j,blocks)
        for k,v in preds.items():
            result[mode+'_'+k] = v
        del z,a
        print(mode,'done in',round(time.time()-start,1),'s',flush=True)
    return pd.DataFrame(result)
