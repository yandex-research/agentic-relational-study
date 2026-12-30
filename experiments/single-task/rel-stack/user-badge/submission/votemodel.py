"""Post-level upvote forecasting and pooling at badge thresholds."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from data import day, HORIZON, sub
from features import bc,hi,lo,at,valid
from language import folds


COLS = ['r_rep','r_rep2','r_up','r_up_365','r_won','r_assoc','b_supporter','b_student','b_teacher',
        'b_yearling','b_popular_question','b_notable_question','b_famous_question','b_view','b_view_last',
        'b_nice_question','b_nice_answer','b_necromancer','b_revival','a_post','a_q','a_ans',
        'a_all_days','a_all_last','a_all_dayw','a_bounty','r_delay','r_eligible','r_gap0','u_net_age']


def post_table(db, date, q, X, train):
    s = db.asof(date)
    t,p,c,h,v = s.t,s.posts,s.comments,s.history,s.votes
    n,m = len(s.users.d),len(p.d)
    owner = np.where(valid(p.u,n),p.u,n)
    age = t-p.d
    v = sub(v,valid(v.p,m))
    vp = v.p
    dt = t-v.d
    up = v.k==2
    lag = age[vp]-dt
    z = {'age':age,'type':p.kind,'body':p.body,'maths':p.maths,'code':p.code,'img':p.img,'link':p.link,
         'bold':p.bold,'quot':p.quote,'thanks':p.thanks,'pars':p.pars,'questions':p.qmarks}
    for key,sel in [('up',up),('dn',v.k==3), ('accept',v.k==1),('bounty',v.k==9), ('early',up&(lag<5)),
                    ('late',up&(lag>=14)),('verylate',up&(lag>=90)),('recent_late',up&(lag>=14)&(dt<365)),
                    ('recent_late2',up&(lag>=14)&(dt<91))]:
        z[key] = bc(m,vp[sel]);z[key+'_last'] = lo(m,vp[sel],dt[sel])
    score = z['score'] = z['up']-z['dn']
    for w in [1,7,30,60,91,182,365,730]:
        z['up'+str(w)] = bc(m,vp[up&(dt<w)])
    z['up_rate'] = z['up']/(age+20)
    z['vfirst'] = hi(m,vp[up],dt[up])
    z['late_rate'] = z['late']/(age+45)
    z['vspan'] = np.maximum(0,z['vfirst']-z['up_last'])
    z['vdelay'] = np.maximum(0,age-z['up_last'])
    z['vlast_frac'] = z['vdelay']/(age+1)
    z['vdecay'] = bc(m,vp[up],(1+dt[up]/45)**-1)
    z['ldecay'] = bc(m,vp[up],(1+dt[up]/180)**-1 * (lag[up]>=14))
    z['days'] = bc(m,np.unique((vp[up].astype('int64')<<14)+dt[up].astype('int64'))>>14)
    cc = valid(c.p,m) & (c.u!=at(owner,c.p))
    z['comments'] = bc(m,c.p[cc])
    z['cm_last'] = lo(m,c.p[cc],t-c.d[cc])
    yy = valid(h.p,m)&(h.k>=4)&(h.k<=9)
    z['edits'] = bc(m,h.p[yy]);z['edit_last'] = lo(m,h.p[yy],t-h.d[yy])
    # Answer context: answer rank, age relative to parent, competing answers,
    # and later activity anywhere on the same thread.
    idx = np.flatnonzero((p.q>=0)&(p.q<m)&(owner<n))
    qi = p.q[idx]
    u = owner[idx]
    z = {k:a[idx] for k,a in z.items()}
    qidx = np.zeros(m,np.int32)
    qidx[q.qid.to_numpy()] = np.arange(len(q),dtype=np.int32)
    ix = qidx[qi]
    z['howlate'] = age[qi]-age[idx]
    z['self'] = u==owner[qi]
    for k in ['age','score','up','up_last','late_up','ans','positive','accepted','ans_last','ans_late',
              'achars_max','achars','aup_max','ascore_max','aup','aup_last','ups','early','week_up','late','late_rate','late_a',
              'last','v30','v91','v365','l91','l365','late365','late91','v_ew','late_ew','unique_days','cm_all',
              'cm_a','edit','bump','closed','lin','lout','bnty','other_late','other_last','views',
              'title','how','compare','code','ntags','tagsoft','tagtheory','tagml','tagstat']:
        z['q_'+k] = q[k].to_numpy()[ix]
    z['share'] = z['up']/(z['q_ups']+1)
    z['position'] = z['score']-z['q_ascore_max']
    z['top'] = z['position']>=0
    z['others'] = z['q_late']-z['late']
    z['other_up'] = z['q_ups']-z['up']
    z['age_ratio'] = age[idx]/(age[qi]+.01)
    z['first_ans'] = np.abs(age[idx]-q.ans_first.to_numpy()[ix])<.001
    z['other_recent'] = z['q_v365']-z['up365']
    z['answer_length'] = z['body']/(1+z['q_achars_max'])
    z['year'] = np.full(len(idx),(t-day('2015-01-01'))/365.)
    for col in ['r_rep','r_up','r_up_365','r_won','b_yearling','a_q','a_ans','a_all_days','a_all_last']:
        z['au_'+col] = X[col].values[u]
    for col in ['a_q','b_popular_question','b_notable_question','b_famous_question','b_view','b_view_last','a_all_last']:
        z['op_'+col] = at(X[col].values,owner[qi],0.)
    z['ix'] = ix
    z['u'] = u
    if train:
        assert db.end >= t+HORIZON
        v = db.votes
        vv = (v.d>t)&(v.d<=t+HORIZON)&(v.k==2)&valid(v.p,m)
        z['next'] = bc(m,v.p[vv])[idx]
    else:
        z['next'] = np.full(len(u),-1)
    return pd.DataFrame(z,dtype=np.float32)


def pool(x, post, f1,f2):
    n = len(x)
    out = {}
    u = post['u'].values.astype('int32')
    q = post['type'].values==1
    a = ~q
    score = post['score'].values
    # Number of additional votes required for score-related badges.
    need = np.where(score<10,10,np.where(score<25,25,100))-score
    need = np.where(need>0,need,999)
    options = [('student',q & (x.b_student.values[u]==0),1),('teacher',a & (x.b_teacher.values[u]==0),1),
               ('revival',a & (post.howlate.values>=30)&(post.q_ascore_max.values<2),2),
               ('necro',a & (post.howlate.values>=60),5),('guru',a & (post.accept.values>0),40)]
    for name,mask,threshold in options:
        miss = threshold-score
        need = np.where(mask & (miss>0),np.minimum(need,miss),need)
        if name!='guru':
            out[name] = bc(n,u[mask&(miss==1)],f1[mask&(miss==1)])
    # Extrapolate small tail probabilities for higher thresholds.
    ratio = (f2/(f1+.0005)).clip(.02,.84)
    p = np.where(need==1,f1,np.where(need>=9,0.,f2*ratio**np.maximum(0,need-2)))
    for key,mask in [('q',q),('a',a),('both',q|a),('high',score>2),('low',score<=2)]:
        uu = u[mask]
        for col,val in [('vote1',f1),('vote2',f2),('badge',p),('off1',p*(need==1)),('off2',p*(need==2))]:
            out[key+col] = bc(n,uu,val[mask])
            out[key+col+'_max'] = hi(n,uu,val[mask])
        out[key+'any'] = -np.expm1(bc(n,uu,np.log1p(-p[mask].clip(0,.999999))))
    # A proxy for likely reputation gain, accounting for the changing
    # value of a question vote. At least one upvote and at least two.
    for key,qrate in [('current',1.),('old',.5)]:
        k = np.where(q,qrate,1.)
        one = bc(n,u,f1*k); two = bc(n,u,f2*k)
        out[key+'exp'] = one+two*1.5
        out[key+'p1'] = -np.expm1(bc(n,u,np.log1p(-(f1*k).clip(0,.999999))))
        out[key+'p2'] = np.clip(two+.5*(one**2-bc(n,u,(f1*k)**2)),0,1)
        for nm,rg in [('a',x.r_gap0.values),('b',x.r_rep2.values-200*x.b_yearling.values)]:
            diff = (np.where(rg<100,100,200)-rg)/10
            elig = (diff>0) & (x.r_eligible.values>0)
            out[key+nm+'power'] = np.where(elig, (one+two)/(np.ceil(diff)**2+.1),0.)
            out[key+nm+'year'] = np.where(elig, np.where(diff<=1,out[key+'p1'],out[key+'p2']*.5**np.maximum(0,np.ceil(diff)-2)),0.)
    # Properties of the questions a user answers.
    for col in ['howlate','self','q_ans','q_age','q_accepted','q_ups','q_late','q_late_rate','q_v365','q_lin',
                'q_views','q_closed','q_aup_max','top','first_ans','position','share','other_recent',
                'op_b_popular_question','op_b_famous_question','answer_length','code','maths','img','link','thanks','pars']:
        arr = post[col].values[a]
        out['ans_'+col] = bc(n,u[a],arr)/np.maximum(x.a_ans.values,1)
        if col.startswith(('q_','op_')):out['ans_max_'+col] = hi(n,u[a],arr)
    return pd.DataFrame({'vp_'+key:val for key,val in out.items()},dtype=np.float32)


def build(dates,loader,db,lang,seed=707,splits=4):
    frames,xs=[],[]
    for d in dates:
        x=loader('x',d,COLS)
        xs.append(x)
        frames.append(post_table(db,d,loader('q',d),x,d!=dates[-1]))
    lengths = list(map(len,frames))
    f = pd.concat(frames,ignore_index=True); del frames
    ix = f.pop('ix').values.astype('int32')
    owners = f.pop('u').values
    kf = folds(len(xs[-1]),seed,splits)[owners.astype('int32')]
    y = f.pop('next').values
    f = pd.concat([f,lang.iloc[ix].reset_index(drop=True)],axis=1).copy()
    ps = np.zeros((2,len(f)),np.float32)
    for threshold in [1,2]:
        for k in range(splits):
            tr = (kf!=k)&(y>=0)
            va = kf==k
            m = CatBoostClassifier(iterations=405 if threshold==1 else 320,learning_rate=.103,depth=7,
                       random_seed=seed+k,l2_leaf_reg=6,task_type='GPU',gpu_ram_part=.45,border_count=96,
                       verbose=False,allow_writing_files=False,thread_count=9)
            m.fit(f.loc[tr],y[tr]>=threshold)
            ps[threshold-1,va] = m.predict_proba(f.loc[va])[:,1]
            print('  upvote threshold, fold',threshold,k+1,flush=True)
    f['u'] = owners
    ret = []; i=0
    for x,L in zip(xs,lengths):
        j = i+L
        ret.append(pool(x,f.iloc[i:j],ps[0,i:j],ps[1,i:j]))
        i = j
    assert i==len(f)
    return ret
