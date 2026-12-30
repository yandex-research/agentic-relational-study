"""Fit the conditional user-level models and combine their probabilities."""
import gc
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pipeline import components
from activation import active_small, convert, fit


def base_columns(head,columns):
    if head=='a':
        return [f for f in columns if not f.startswith(('s_','q_','v_','r_base','r_edit','r_ann','r_late','r_delay'))
                or f.startswith(('q_mean_','s_stud','s_teach','s_ask','s_almost'))]
    if head=='p':
        return [f for f in columns if not f.startswith(('q_mean','a_direct','u_','v_'))
                or f in ['u_age','u_net_age','u_year','u_newacct','u_id_delta','u_loc','u_fields','u_bio']]
    if head=='v':
        return [f for f in columns if f.startswith(('q_','v_','b_view','b_popular','b_notable','b_famous','i_',
                    'a_q','a_ans','a_comment','a_accept','r_upq','u_year','u_age','u_net_age','u_newacct'))]
    raise KeyError(head)


def subset(x,head):
    if head=='v':return x.a_q.values>0
    if head=='p':return x.a_post.values>0
    return np.ones(len(x),bool)


def select(store,head,dates):
    cols=base_columns(head,store.load('x',dates[0]).columns)
    frames=[]
    for d in dates:
        f=store.load('x',d)
        idx=subset(f,head)
        pieces=[f.loc[idx,cols]]
        parts={'a':['lang','eng'],'v':['tr'],'p':['tr','lang','vp','eng']}[head]
        for key in parts:
            a = store.load(key,d)
            if key=='eng' and head=='p':
                a = a.filter(regex='^(e_first|e_assumed|e_can|e_rep|e_newly|e_could)')
            pieces.append(a.loc[idx])
        frames.append(pd.concat(pieces,axis=1,copy=False))
    return pd.concat(frames,ignore_index=True)


def training_info(store,head):
    ys,ts,ages=[],[],[]
    for rev,d in enumerate(store.train):
        y,x = store.load('y',d),store.load('x',d)
        i = subset(x,head)
        t = components(x,y)
        ts.append(t.loc[i]);ys.append(y.loc[i]);ages.append(np.full(i.sum(),len(store.train)-1-rev,np.float32))
    return pd.concat(ts,ignore_index=True),pd.concat(ys,ignore_index=True),np.concatenate(ages)


def tree(x,t,v,age,head,seed,member):
    condition = dict(a=t.pv.values==0,p=t.v.values==0,v=np.ones(len(x),bool))[head]
    # Modest diversity in depth, amount of smoothing, and time weighting.
    configs={
            'v':[(1500,7,.075,6,0.),(1250,8,.065,10,.045),(1750,6,.077,5,.018)],
            'p':[(1150,7,.075,6,0.),(1050,8,.066,9,.065),(1500,6,.079,4,.038)],
            'a':[(1800,7,.077,6,0.),(1800,6,.083,5,.04)]}
    iterations,depth,lr,l2,decay=configs[head][member]
    m=CatBoostClassifier(iterations=iterations,depth=depth,learning_rate=lr,l2_leaf_reg=l2,
            random_seed=seed,task_type='GPU',gpu_ram_part=.64,border_count=128,verbose=False,
            allow_writing_files=False,thread_count=9)
    weights = None
    if decay:
        weights=np.exp(-age[condition]*decay)
        weights=weights/weights.mean()
    m.fit(x.loc[condition],t.loc[condition,head],sample_weight=weights)
    return m.predict_proba(v)[:,1]


def neural_active(store,x,t,y,v,seed):
    aux = pd.concat([store.load('aux',d) for d in store.train],ignore_index=True)
    cols = list(dict.fromkeys(active_small(store.load('x',store.cutoff).columns)+
             list(store.load('eng',store.cutoff).columns)+list(store.load('lang',store.cutoff).columns)))
    x,v=convert(x[cols],v[cols])
    Y=np.c_[t.a,t.a,y.support,y.bio,y.student,y.teacher,y.other,aux.values,t.p,t.v,t['all']].astype('float32')
    W=np.ones_like(Y);W[:,0]=6*(1-t.pv);W[:,1]=2.;W[:,-3:]=.25
    preds=[]
    for i in range(6):
        pars=[{},dict(hidden=(256,128),drop=.25),dict(hidden=(192,128,64),drop=.35)][i%3]
        weights=W.copy()
        if i%3==2:weights[:,2:]*=.2
        p=fit(x,v,Y,weights,seed=seed+i,epochs=15,**pars)
        preds.append(p[8:].mean(0))
    return np.mean(preds,axis=0)


def neural_passive(store,x,t,y,v,head,seed):
    if head=='p':
        use = [c for c in x.columns if c.startswith(('s_','r_','u_age','u_net_age','u_fields','u_newacct',
               'b_','a_all','a_q','a_ans','a_post','a_direct','a_accepted','a_bounty','a_com_else','i_',
               'tr_','vp_','lang_','e_'))]
        Y=np.c_[t.p,t.pv,y.year,y.score,y.student,y.teacher,t['all'],t.a]
        W=np.ones_like(Y,dtype='float32');W[:,0]=6*(1-t.v);W[:,1]=.5
        logs=['vp_bothany','vp_bothbadge','vp_bothvote1','vp_bothvote2','vp_currentayear','vp_currentbyear']
    else:
        use = [c for c in x.columns if c.startswith(('q_','v_','b_view','b_popular','b_notable','b_famous',
                'a_q','a_ans','i_','r_upq','tr_'))]
        milestones = np.vstack([store.load('milestones',d).values[subset(store.load('x',d),'v')] for d in store.train])
        Y=np.c_[t.v,milestones,t['all']]
        W=np.ones_like(Y,dtype='float32');W[:,0]=5;W[:,-1]=.3
        logs=[]
    logs+=['tr_h_pooled','tr_h_unclaimed','tr_h_new','tr_h_free','tr_h_next','tr_h_tier1','tr_h_tier2']
    def inputs(a):
        return pd.concat([a[use],np.log(a[logs]+.0001).add_prefix('log_')],axis=1)
    x,v=convert(inputs(x),inputs(v))
    preds=[]
    for i in range(6):
        pars=[dict(hidden=(192,128,64),drop=.25),dict(hidden=(256,128),drop=.2),
              dict(hidden=(192,128,64),drop=.35)][i%3]
        weight=W.copy()
        if i%3==2:weight[:,1:]*=.2
        p=fit(x,v,Y,weight,seed=seed+i,epochs=20,**pars)
        preds.append(p[7:].mean(0))
    prediction=np.mean(preds,axis=0)
    if head=='v':
        import setmodel
        local=setmodel.predict(store,x,v,Y,seed)
        prediction=.61*prediction+.39*local
    return prediction


def predict(store,seed=0,debug=None):
    import torch
    preds={}
    start=time.monotonic()
    def log(*args):print('Train %.1fs' % (time.monotonic()-start),*args,flush=True)
    for head in ['v','p','a']:
        idx = subset(store.load('x',store.cutoff),head)
        def restore(values):
            p=np.zeros(len(idx))
            p[idx]=values
            return p
        x=select(store,head,store.train)
        v=select(store,head,[store.cutoff])
        t,y,age=training_info(store,head)
        log(head,'training',x.shape)
        members=[]
        for i in range(2 if head=='a' else 3):
            pt=tree(x,t,v,age,head,seed+123+37*i,i)
            if debug:debug(head+'cb'+str(i),restore(pt))
            members.append(pt)
            log(head, 'CatBoost',i+1)
        prob=np.mean(members,axis=0)
        if head=='a':
            neural=neural_active(store,x,t,y,v,seed)
            if debug:debug('ann',restore(neural))
            prob=.30*prob+.70*neural
        else:
            neural=neural_passive(store,x,t,y,v,head,seed)
            if debug:debug(head+'nn',restore(neural))
            if head=='v':
                prob=.22*prob+.74*neural+.04*v.tr_h_pooled.values
            else:
                prob=.38*prob+.62*neural
        preds[head]=restore(prob)
        if debug:debug(head,preds[head])
        log(head,'done')
        del x,t,y,v
        gc.collect()
        torch.cuda.empty_cache()
    # Chain rule: p is conditioned on no v, a on neither p nor v.
    return (1-(1-preds['v'])*(1-preds['p'])*(1-preds['a'])).clip(1e-8,1-1e-8)
