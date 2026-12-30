"""Transfer from single-question histories to authors of many questions.

ViewCount is absent, and the badges don't have PostId. We can attribute
historical view milestones exactly to threads of users with a single question.
Use such data to estimate how much attention a question has received, based
on its age, text and whole-thread activity. Use the models with historical
badge counts/timing to form user-level features. All transfer models are
cross-fitted by user.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from data import day
from features import bc, lo, hi, VIEW, at
from language import folds


def time_axis(db):
    # Sitewide activity clock, measured by late votes. Only use differences
    # over *past* intervals; no extrapolation of actual future activity.
    v = db.votes
    ok = (v.k==2)&(v.p>=0)&(v.p<len(db.posts.d))&(v.d-at(db.posts.d,v.p,1e9)>45)
    daily = np.bincount(v.d[ok].astype(int), minlength=int(db.end)+1)
    return np.cumsum((daily/200.)**.72)


def stamp(q, date, num, labels, db, axis, lang):
    t = day(date)
    qu = q['qu'].to_numpy()
    take = qu<num
    sub = q.loc[take].reset_index(drop=True)
    u = sub.pop('qu').to_numpy()
    sub = sub.drop(columns='qid')
    sub['traffic_days'] = axis[int(t)] - axis[(t-sub.age.values).astype(int)]
    sub['year'] = (t-day('2015-01-01'))/365
    sub = pd.concat([sub,lang.iloc[:len(q)].loc[take].reset_index(drop=True)],axis=1).astype(np.float32)
    pop = db.badges
    prev = (pop.d<=t)&(pop.u<num)&(pop.u>=0)
    badges, totals = [], []
    for bd in VIEW:
        m = prev & (pop.b==bd)
        owners, dt = pop.u[m], (t-pop.d[m]).astype(np.float32)
        counts = bc(num,owners)
        totals.append(counts)
        ix = np.argsort(owners,kind='stable')
        rank = np.arange(len(ix))-np.repeat(np.cumsum(counts)-counts,counts.astype(int))
        badges.append((dt[ix],owners[ix],rank.astype(np.int32)))
    qs = bc(num,u)
    return dict(q=sub,u=u,qs=qs,num=num,badges=badges,totals=totals,axis=axis,t=t,
                y=labels['view'].values[u] if labels is not None else -np.ones(len(u),np.int8))


def _cat(x,y,mask,valid,iterations,depth,seed,device='GPU',l2=8):
    extra = {'gpu_ram_part': .50} if device=='GPU' else {}
    m = CatBoostClassifier(iterations=iterations, depth=depth, learning_rate=.078, random_seed=seed,
        l2_leaf_reg=l2, task_type=device, border_count=96, thread_count=9, verbose=False,
        allow_writing_files=False, **extra)
    m.fit(x.loc[mask],y[mask])
    return m.predict_proba(x.loc[valid])[:,1]


def fit_base(periods, seed=715, splits=4):
    """Infer past popularity P(Popular at or before t | thread), etc., and
    the near-term Popular hazard given not yet earned."""
    x = pd.concat([s['q'] for s in periods],ignore_index=True)
    u = np.concatenate([s['u'] for s in periods])
    one = np.concatenate([s['qs'][s['u']]==1 for s in periods])
    ts = np.concatenate([np.stack([n[s['u']] for n in s['totals']],axis=1) for s in periods])
    y = np.concatenate([s['y'] for s in periods])
    kf = folds(periods[-1]['num'],seed,splits)[u]
    oof = np.zeros((len(u),4),np.float32)
    # Subsample repeated snapshots for the status models; enough examples
    # while avoiding overfitting a time series within the same user.
    keep = np.random.default_rng(seed).random(len(u)) < .43
    for k in range(splits):
        va = kf==k
        tr = ~va & one & keep & (y>=0)
        for j in range(3):
            oof[va,j] = _cat(x,(ts[:,j]>0).astype(np.int32),tr,va,270 if j==0 else 210,6,seed+7*k+j)
        tr = ~va & one & (ts[:,0]==0) & (y>=0)
        oof[va,3] = _cat(x,y,tr,va,275,6,seed+33*k,l2=6)
        print('  traffic fold',k+1,flush=True)
    for s, prob, fold in zip(periods,np.split(oof,np.cumsum([len(s['u']) for s in periods])[:-1]),
                              np.split(kf,np.cumsum([len(s['u']) for s in periods])[:-1])):
        s.update(prob=prob,fold=fold)


def _assign(s):
    # For successive milestones, match the oldest awards first, considering
    # how long the question has been out, the previous award and how likely
    # the thread looks to pass this threshold.
    n,u,p = s['num'],s['u'],s['prob']
    age = s['q'].age.to_numpy()
    out = []
    tier = np.zeros(len(u),np.int32)
    for j,(d,ids,rank) in enumerate(s['badges']):
        a = np.full(len(u),-1.,np.float32)
        odds = logit(np.clip(p[:,j],1e-5,1-1e-5))
        remaining = np.flatnonzero((s['totals'][j][u]>0)&(tier==j))
        for r in range(min(32,rank.max(initial=0)+1)):
            time = np.full(n,-1.,np.float32)
            time[ids[rank==r]]=d[rank==r]
            remaining = remaining[time[u[remaining]]>=0]
            ii = remaining
            if not len(ii):break
            dt = time[u[ii]]
            lag = age[ii]-dt
            score = odds[ii]+2.0*np.log((np.maximum(0,lag)+25)/(age[ii]+25))
            allowed = lag>=-1
            if j:
                delay = out[-1][ii]-dt
                allowed &= delay>=-.1
                score += np.log((np.maximum(0,delay)+30)/(out[-1][ii]+30))
            score = score.astype('float32')
            score[~allowed] = -1.e3
            # Ties in this greedy matcher are resolved by post time.
            best = hi(n,u[ii],score,-99.)
            inds = ii[score==best[u[ii]]]
            jx = np.unique(u[inds],return_index=True)[1]
            chosen = inds[jx]
            a[chosen] = time[u[chosen]]
            tier[chosen] += 1
            remaining = remaining[a[remaining]<0]
        out.append(a)
    s['tier'],s['past'] = tier,out


def _transition_features(s):
    # Normalize time using the previous spacing. Roughly 1.5 more
    # 1k intervals to reach Notable, 5 more 1.5k intervals to reach Famous.
    q, tier = s['q'], s['tier']
    ix = np.flatnonzero((tier==1)|(tier==2))
    qi = q.iloc[ix]
    second = tier[ix]==2
    age = qi.age.to_numpy()
    p,n,_ = [a[ix] for a in s['past']]
    wait = np.where(second,n,p)
    prev = np.where(second,p,age)
    factor = np.where(second,5.,1.5)
    delta = np.maximum(0,prev-wait)
    axis,t = s['axis'],s['t']
    syn = lambda time: axis[int(t)]-axis[(t-time).astype(int)]
    eff = syn(wait)
    edur = np.maximum(0,syn(prev)-eff)
    features = {'stage':tier[ix], 'wait':wait,'p':p,'dur':delta,'eff':eff,'edur':edur,
                'age':age,'tp':age-p,'ratio':wait/(delta+2), 'eff_ratio':eff/(edur+2),
                'target':factor*delta,'gap':factor*delta-wait,'ratio_next':(wait+91)/(delta+2),
                'rel':(wait+45)/(factor*delta+2),'eff_rel':(eff+45)/(factor*edur+2),
                'gap_e':factor*edur-eff,'np_rel':np.where(second,(p-n)/(age-p+2),0.),
                'year':qi.year.values,'late':qi.late.values,'late_rate':qi.late_rate.values,
                'last':qi.late_last.values,'other':qi.other_last.values,'votes':qi.ups.values,
                'recent':qi.late365.values,'votes91':qi.late91.values,'link':qi.lin.values,
                'excess':qi.lang_excess.values,'txt':qi.lang_views.values}
    s['ix'] = ix
    s['trans'] = pd.DataFrame(features,dtype=np.float32)


def fit_transitions(periods, seed=715):
    for s in periods:
        _assign(s)
        _transition_features(s)
    x = pd.concat([s['trans'] for s in periods],ignore_index=True)
    y = np.concatenate([s['y'][s['ix']] for s in periods])
    fold = np.concatenate([s['fold'][s['ix']] for s in periods])
    one = np.concatenate([s['qs'][s['u'][s['ix']]]==1 for s in periods])
    out = np.zeros(len(x),np.float32)
    for k in np.unique(fold):
        tr = (fold!=k)&one&(y>=0)
        out[fold==k] = _cat(x,y,tr,fold==k,220,5,seed+int(k),device='CPU',l2=5)
    i = 0
    for s in periods:
        ix=s['ix']
        s['p_next'] = out[i:i+len(ix)]
        i += len(ix)


def _conditional(p, n, u, totals, allowed):
    # Soft alternative to the hard matching: adjust a common log-odds
    # offset per author to reproduce the observed milestone counts.
    count = bc(n,u[allowed])
    ix = allowed & (totals[u]>0) & (totals[u]<count[u])
    odds = logit(p[ix].clip(1e-6,.999999))
    uid = u[ix]
    shift = np.zeros(n,np.float32)
    for _ in range(9):
        prob = expit(odds+shift[uid])
        shift += np.clip((totals-bc(n,uid,prob))/(bc(n,uid,prob*(1-prob))+.0001),-3,3)
    soft = (allowed & (totals[u]>=count[u])).astype(np.float32)
    soft[ix] = expit(odds+shift[uid])
    return soft


def aggregate(s):
    q,u,n,qs,p = s['q'],s['u'],s['num'],s['qs'],s['prob']
    tier,ix = s['tier'],s['ix']
    x = {}
    def agg(name,a,mean=False):
        v = x[name] = bc(n,u,a)
        mx = x[name+'_max'] = hi(n,u,a,-10.)
        if mean: x[name+'_avg'] = v/np.maximum(qs,1)
        else: x[name+'_less'] = v-np.maximum(mx,0)
    for i,b in enumerate(['pop','notable','famous']):
        agg('past_'+b,p[:,i])
        tot = s['totals'][i]
        x['diff_'+b] = x['past_'+b]-tot
        x['rel_'+b] = (x['past_'+b]+.1)/(tot+.1)
    agg('h_base',p[:,3])
    for col in q.columns:
        if col.startswith('lang_'): agg(col,q[col].values,mean=True)
    newest = lo(n,s['badges'][0][1],s['badges'][0][0])
    soft = _conditional(p[:,0],n,u,s['totals'][0],q.age.values>=newest[u])
    free = 1.-soft
    m0 = tier==0
    agg('h_free',p[:,3]*free)
    agg('h_unclaimed',p[:,3]*m0)
    agg('h_promising',p[:,0]*free)
    agg('h_uncertain',p[:,0]*(1.-p[:,0])*free)
    agg('h_entries',p[:,3]*(q.age.values>=130))
    for col in ['age','late','late_ew','late_rate','views']:
        agg('rem_'+col,q[col].values*free)
    for col in ['last','late_last']:
        x['rem_'+col] = lo(n,u[m0],q[col].values[m0])
    h = np.where(m0,p[:,3],0.)
    h[ix] = s['p_next']
    for j in [1,2]:
        agg('h_tier'+str(j),h*(tier==j))
    for col in ['rel','eff_rel','ratio_next','dur','gap']:
        a = s['trans'][col].values
        x['trans_'+col+'_max'] = hi(n,u[ix],a)
        x['trans_'+col+'_min'] = lo(n,u[ix],a)
    agg('h_next',h)
    agg('h_new',np.where(m0,0.,h)+p[:,3]*free)
    x['h_pooled'] = -np.expm1(bc(n,u,np.log1p(-h.clip(0,.99999))))
    return pd.DataFrame({'tr_'+k:v for k,v in x.items()},dtype=np.float32)


def build(dates, loader, db, lang, seed=715):
    axis=time_axis(db)
    periods = [stamp(loader('q',d),d,len(loader('x',d,['u_age'])),
                     loader('y',d) if d!=dates[-1] else None, db,axis,lang) for d in dates]
    fit_base(periods,seed)
    fit_transitions(periods,seed)
    return [aggregate(s) for s in periods],periods
