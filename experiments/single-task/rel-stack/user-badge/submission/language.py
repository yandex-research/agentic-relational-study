"""Cross-fitted post demand and profile signals.

These are fitted on the historical database, never on a query table. Text
weights for any user are learned from *other* users. For temporal validation
this module only sees the database at the validation cutoff.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
import duckdb
from data import ROOT


def ridge(X, Y, Z, alpha=5., steps=35):
    """Sparse multi-output ridge by diagonally preconditioned CG."""
    X = sp.csr_matrix(X,dtype=np.float32)
    Z = sp.csr_matrix(Z,dtype=np.float32)
    Y = np.asarray(Y,dtype=np.float32)
    mu = Y.mean(axis=0)
    Y = Y-mu
    X = sp.hstack([X, np.full((X.shape[0],1),.05,np.float32)],format='csr')
    Z = sp.hstack([Z, np.full((Z.shape[0],1),.05,np.float32)],format='csr')
    D = np.ascontiguousarray(1/(alpha+X.power(2).sum(axis=0).A.T))
    R = np.asarray(X.T @ Y)
    P = R * D
    W = np.zeros_like(R)
    dot = (P * R).sum(axis=0)
    for _ in range(steps):
        H = X.T @ (X @ P) + alpha*P
        scale = (dot/(1e-20+(H*P).sum(axis=0)))
        W += P*scale
        R -= H*scale
        V = R*D
        new = (V*R).sum(axis=0)
        P = V+P*(new/(dot+1e-20))
        dot=new
    return Z @ W + mu


def tf(text, nmin=9, ns=(1,1), **kw):
    return TfidfVectorizer(min_df=nmin, ngram_range=ns, dtype=np.float32, sublinear_tf=True,
                           strip_accents='unicode', smooth_idf=True, **kw).fit_transform(text)


def folds(n, seed=674, splits=5):
    return np.random.default_rng(seed).integers(splits,size=n)


def extract(date, table, columns, extra='', text=True):
    path = ROOT/'db'/(table+'.parquet')
    with duckdb.connect() as con:
        con.sql('set threads=6')
        frame = con.sql(f"select {columns} from '{path}' where CreationDate<=timestamp '{date}' {extra} order by Id").df()
        return frame.fillna('') if text else frame


def profile(date, x):
    u = extract(date,'users','DisplayName,Location,WebsiteUrl,AboutMe')
    assert len(u)==len(x)
    nm = u.DisplayName.str.lower().str.replace(r'\d+','0',regex=True)
    full = nm.str.replace(r'[^a-z0 ]','',regex=True)
    geo = u.Location.str.lower().str.replace(r'\d+','0',regex=True)
    web = u.WebsiteUrl.str.lower().str.replace(r'^https?://(www\.)?', '',regex=True).str.split('/').str[0].fillna('')
    bio = u.AboutMe.str.replace(r'<[^>]+>', ' ',regex=True)
    letters = tf('^'+full+'$', 30,(2,4),analyzer='char',max_features=45000)
    geo = tf(geo,8,(1,2),token_pattern=r'(?u)\b\w+\b')
    txt = tf(bio,10,(1,2),stop_words='english',max_features=30000)
    web = tf(web,10,(1,2))
    nm = tf(nm,10)
    # Control for user age and, especially, network seniority.
    ctl = [x.u_age//365, x.u_newacct, np.floor(np.log1p(x.u_net_age)), (x.u_bio>0).astype(int),
           (x.u_loc>0).astype(int), (x.u_url>0).astype(int), x.u_multi, x.u_anon]
    ctl = sp.csr_matrix(pd.get_dummies(pd.DataFrame(np.stack(ctl,1)).astype(int),columns=list(range(len(ctl))),dtype=np.float32).values)
    X = sp.hstack([letters*.7,nm*.55,geo,web,txt*1.25,ctl*.25],format='csr')
    target = {'post':x.a_post>0,'q':x.a_q>0,'pro':(x.a_ans>0)|(x.a_com_else>0),
              'repeat':x.a_direct_days>1, 'supp':x.b_supporter>0, 'assoc':x.r_assoc>0,
              'later':(x.u_age-x.a_direct_last)>30,'loyal':x.a_direct_days>=5,
              'informed':x.b_informed>0, 'come':x.a_after_join>30}
    Y = pd.DataFrame(target).values.astype(np.float32)
    out = np.zeros_like(Y)
    f = folds(len(u))
    with threadpool_limits(limits=1):
        for k in np.unique(f):
            tr = f!=k
            out[~tr] = ridge(X[tr],Y[tr],X[~tr],alpha=10.,steps=24)
    return pd.DataFrame(out,columns=['lang_'+key for key in target])


def threads(date, q, x):
    """Learn question topic effects on traffic from the content of other
    questions. Include proxies from both early and late voting, and model
    residual view-badge demand after controlling for vote history.
    """
    from catboost import CatBoostClassifier
    p = extract(date, 'posts',"Id,Title,Tags,regexp_replace(Body,'<[^>]+>', ' ', 'g') as txt",'and PostTypeId=1')
    assert (p.Id.values==q.qid.values).all()
    title = tf(p.Title,8,(1,2),max_features=70000)
    tag = tf(p.Tags,5,token_pattern=r'<([^<>]+)>')
    body = tf(p.txt.str.slice(0,2500),20,(1,1),stop_words='english',max_features=50000)
    u = q.qu.values
    qs = np.bincount(u,minlength=len(x)+1)
    # Ground truth number of view milestones passed, by user.
    observed = np.vstack([np.r_[x['b_'+b+'_question'].values,0] for b in ['popular','notable','famous']])
    eligible = (u < len(x)) & (q.age.values>45)
    age = q.age.values
    # Non-text controls for allocating users' historic badges to posts.
    keys = ['age','up','dn','score','up_last','late_up','ans','positive','accepted','ans_late','self',
            'ans_last','ans_after','aup','aup_max','aup_last','adn','alate_max','ups','first','last','span',
            'early','week_up','late','late_rate','late_a','v91','l91','l365','unique_days','cm_all','cm_own',
            'cm_a','edit','edit_self','tweet','bump','closed','lin','lout','bnty','other_late','other_last']
    controls = q[keys].values
    # Text features have different degrees of regularization. Fit the vocabulary
    # once on the historical DB (no query information) and weights out-of-fold.
    X = sp.hstack([title,tag*.8,body*.85],format='csr')
    f = folds(len(x)+1)[u]
    vals = np.empty((len(p),8),np.float32)
    names = ['early','traffic','late','answer','views','pop','excess','excess_all']
    for k in np.unique(f):
        tr = (f!=k)&eligible
        single = (qs[u]==1)&tr
        yy = []
        ctrl = controls[single]
        # Single-question users provide direct attribution supervision.
        probs = []
        for i,col in enumerate(observed):
            cb = CatBoostClassifier(iterations=155,learning_rate=.1,depth=6,random_seed=38+i,
                          l2_leaf_reg=4,verbose=False,allow_writing_files=False,thread_count=8)
            cb.fit(ctrl,(col[u[single]]>0).astype(int))
            base = cb.predict_proba(controls)[:,1].clip(.0001,.9999)
            probs.append(base)
            # For multi-question users infer fractional outcomes via a common
            # log odds offset that matches each known badge total.
            b = logit(base)
            ix = (col[u]>0)&(col[u]<qs[u])&(f!=k)
            uid = u[ix]; ref = b[ix]
            mask = (col>0)&(col<qs)
            shift = np.zeros(len(col))
            for _ in range(10):
                prob = expit(ref+shift[uid])
                err = col-np.bincount(uid,weights=prob,minlength=len(col))
                deriv = np.bincount(uid,weights=prob*(1-prob),minlength=len(col))
                shift[mask] += np.clip(err[mask]/(.001+deriv[mask]),-3,3)
            soft = (col[u]>=qs[u]).astype(float); soft[ix] = expit(ref+shift[uid])
            yy.append(soft)
        y = np.array(yy).T
        probs = np.array(probs).T
        raw = np.array([np.log1p(q.week_up.values), np.log1p(q.late.values),
                        np.log1p(q.l91.values), np.log1p(q.ans.values), y.sum(1),y[:,0],
                        y[:,0]-probs[:,0],(y-probs).sum(1)]).T
        # Center targets by post age.
        ab = (age//120).astype(int)
        num = np.bincount(ab[tr],minlength=ab.max()+1)
        for j in range(6):
            acc = np.bincount(ab[tr],weights=raw[tr,j],minlength=len(num))
            raw[:,j] -= (acc/np.maximum(num,1))[ab]
        with threadpool_limits(limits=1):
            vals[f==k] = ridge(X[tr],raw[tr],X[f==k],alpha=3.0,steps=32)
    return pd.DataFrame(vals,columns=['lang_'+s for s in names])
