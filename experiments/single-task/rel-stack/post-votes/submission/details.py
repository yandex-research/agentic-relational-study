"""Additional evidence about repeat interest in a thread, as of a cutoff."""
import numpy as np
import pandas as pd
from timeline import read, arr, Stream
from features import vote_signals


# Broad subject groups on Cross Validated. A tag can fall into several groups.
CATEGORIES = {
    'deep': r'neural-net|deep-learning|backpropagation|lstm|recurrent-neural|keras|attention|convolutional|tensorflow|autoencoder|transformer|pytorch|reinforcement-learning',
    'ml': r'machine-learning|ensemble|classification|boosting|random-forest|<svm|regularization|feature-|learning|cross-validation|<pca>|<prediction>|<clustering>|<optimization>|<loss-functions>|<dimensionality-reduction>|<k-means>|<lasso>',
    'prob': r'probability|<distribution|normal-distribution|<bayes|variance>|<mathematical-statistics>|<random-variable|<self-study>|<proof>|<calculus>|combinatorial',
    'applied': r'<r>|<stata>|<spss>|<sas>|mixed-model|lme4|<anova>|random-effects|multilevel|<survival>|<epidemiology>|<repeated-measures>',
    'concept': r'intuition|definition|interpretation|terminology|<references>|<teaching>|<history>|<philosophical>',
    'code': r'python|scikit|pandas|tensorflow|<r>|stata|spss|<sas>|<matlab>',
}


class Details:
    def __init__(self, db):
        x = read('postHistory', 'PostId PostHistoryTypeId Text', db.until)
        ii = arr(x.PostId)
        k = arr(x.PostHistoryTypeId)
        keep = (ii>=0) & (ii<db.np) & (k<=9)
        post, typ, d = ii[keep], (k[keep]-1)%3, arr(x.d)[keep]
        text = x.Text[keep].fillna('')
        # Title, body and tags are all versioned. No use of the final
        # (possibly future-edited) strings from the posts table.
        t = typ==0
        title = text[t]
        low = title.str.lower()
        self.titles = Stream(post[t], d[t], length=title.str.len(),
            maths=title.str.count(r'\$'), ask=low.str.contains(r'\?'),
            wh=low.str.contains(r'\b(?:what|why|which|when)\b'),
            how=low.str.contains(r'\bhow\b'),
            vs=low.str.contains(r'\bvs\b|versus|differenc|comparison|relation|compari|better|compare'),
            specific=low.str.contains(r'\b(?:my|i|me|this|problem|these|help|error)\b'),
            soft=low.str.contains(r'\b(?:r|python|spss|scikit|sklearn|sas|matlab|lmer|stata)\b'))
        t = typ==1
        b = text[t]
        self.bodies = Stream(post[t], d[t], length=b.str.len(),
                             math=b.str.count(r'\$'), code=b.str.count('    |```|`'))
        t = typ==2
        self.tags = Stream(post[t], d[t], **{
            key:text[t].str.contains(pat) for key,pat in CATEGORIES.items()})

        x = read('badges', 'UserId Name', db.until)
        names = ['Popular Question','Notable Question','Famous Question']
        x = x[x.UserId.notna() & x.Name.isin(names)]
        self.badge = Stream(arr(x.UserId), arr(x.d),
                            name=pd.Categorical(x.Name,categories=names).codes)
        self.nu = max(db.owner.max(), self.badge.q.max())+1

    def content(self, db, t, f):
        def version(x):
            n = x.to(t)
            sel = np.zeros(db.np, dtype='int32')
            # Keep the last published version as of t.
            sel[x.q[:n]] = np.arange(n)
            return sel
        body = version(self.bodies)
        for pre,x,k in [('t_',self.titles,version(self.titles)),
                        ('b_',self.bodies,body), ('tag_',self.tags,version(self.tags))]:
            for col in vars(x):
                if col not in ['d','q']:
                    f[pre+col] = getattr(x,col)[k[db.qpost]]
        a = db.answers
        i = a.until(t)
        for c in ['length','code']:
            vals = getattr(self.bodies,c)[body[a.p[i]]]
            f['ans_'+c] = db.cnt(a.q[i], vals)

    def user(self, db, t, f, days):
        # Owner badges indicate views crossing 1k/2.5k/10k. The badge table
        # doesn't say *which* of their questions: discount in proportion to
        # the attention received by their other questions.
        owner = db.owner[db.qpost]
        known = (owner>=0) & (db.qday<t)
        def usr(q,w=None):
            v = np.bincount(q,w,minlength=self.nu)
            return np.where(known,v[owner],0.)
        f['nques'] = usr(owner[known])
        total_days = usr(owner[known],days[known])
        share = (days+2)/(total_days+2)
        b = self.badge
        i = b.until(t)
        for r,code in enumerate(['pop','note','fame']):
            j = b.name[i]==r
            u,d = b.q[i][j],b.d[i][j]
            rec = np.zeros(self.nu,dtype='int32')
            np.maximum.at(rec,u,d)
            last = rec[owner]
            f[code+'_rec'] = np.where(known & (last>db.qday),t-last,9999)
            f[code+'_wt'] = np.minimum(1,usr(u)*share)

    def answers(self, db, t, f):
        v = db.v
        i = v.until(t)
        npos = np.bincount(v.p[i],v.kind[i]==2,minlength=db.np)
        net = npos - np.bincount(v.p[i],v.kind[i]==3,minlength=db.np)
        a = db.answers
        ai = a.until(t)
        qa = a.q[ai]
        active = net[a.p[ai]]>0
        f['answered'] = (db.cnt(qa,active) + db.cnt(v.q[i][v.kind[i]==1]))>0
        f['ans_old'] = db.cnt(qa,(a.d[ai]-db.qday[qa]>90)&active)
        maxscore = np.zeros(db.n)
        np.maximum.at(maxscore,qa,net[a.p[ai]])
        f['qscore'] = net[db.qpost].clip(0)
        f['netratio'] = (f['qscore']+1)/(f['qscore']+maxscore+2)
        # Concentration of votes among the answers in each thread.
        mx = np.zeros(db.n)
        up = npos[a.p[ai]]
        np.maximum.at(mx,qa,up)
        f['amax'] = mx
        f['ashare'] = mx/(db.cnt(v.q[i],(v.kind[i]==2)&v.a[i])+1)
        ap = v.p[i][v.kind[i]==1]
        f['accup'] = db.cnt(db.index[ap],npos[ap])
        h = db.h
        r = h.until(t)
        closed = np.zeros(db.n,dtype=int)
        j = np.isin(h.kind[r],[10,11,35,37,38])
        closed[h.q[r][j]] = (h.kind[r][j]!=11)
        f['closed_now'] = closed

    def activity(self, db, t, f):
        x = db.days
        i = x.until(t)
        q,d = x.q[i], x.d[i]
        lag = t-d
        u,both,quiet,_,_,_,_ = vote_signals(x,i)
        cq,ca = x.qu[i]>0, x.au[i]>0
        visits = db.cnt(q,u&quiet)
        f['qtaker'] = (db.cnt(q,quiet&cq)+4)/(visits+7)
        f['ataker'] = (db.cnt(q,quiet&ca)+4)/(visits+7)

        # Distinct active periods and largest surge in a week.
        j = u & quiet
        order = np.lexsort((d[j],q[j]))
        qs, ls = q[j][order], lag[j][order]
        def boundary(period):
            return np.r_[True, (np.diff(qs)!=0) | (np.diff((ls-1)//period)!=0)]
        f['periods91'] = db.cnt(qs[boundary(91)])
        f['recent30'] = db.cnt(qs[boundary(30)&(ls<=730)])
        start = np.flatnonzero(boundary(7))
        burst = np.zeros(db.n)
        np.maximum.at(burst,qs[start],np.diff(np.r_[start,len(qs)]))
        f['burstfrac'] = burst/(visits+2)

        age = np.maximum(0,t-db.qday)
        tau = 340
        g = np.exp(-lag/tau)
        norm = 91/(tau*(-np.expm1(-age/tau))+50)
        for key,z in [('qo',cq&~ca), ('ao',ca&~cq), ('qa',both), ('qday',cq),
                      ('aday',ca), ('unday',u), ('an',x.au[i])]:
            f['r_'+key] = db.cnt(q,z*quiet*g)*norm
        recent = db.cnt(q,u*quiet*np.exp(-lag/120))*91/(120*(-np.expm1(-age/120))+50)
        f['r_qratio'] = (f['r_qday']+.5)/(f['r_unday']+.8)
        f['r_aratio'] = (f['r_aday']+.5)/(f['r_unday']+.8)
        f['r_together'] = (f['r_qa']+.2)/(f['r_unday']+.8)
        f['r_trend'] = (recent+.12)/(f['r_unday']+.12)
        f['r_drift'] = (f['r_unday']+.12)/(visits*91/(age+150)+.12)
        for key,z in [('ed',x.edit[i]==0), ('ed1',x.edit[i]==1)]:
            f['r_'+key] = db.cnt(q,(z&u&(x.age[i]>4))*g)*norm
        z = (u & quiet)*np.exp(-lag/950)
        f['yearback_u'] = (db.cnt(q,z*(((lag-1)%365)>=274))+.6)/(db.cnt(q,z)+2.4)
        self.user(db,t,f,db.cnt(q,u))

    def graph(self, db, t, f):
        # Popularity of threads linking to and linked from the question.
        for l,col,pre in [(db.inc,'src','from'),(db.out,'tgt','to')]:
            i = l.until(t)
            post = getattr(l,col)[i]
            valid = (post>=0)&(post<db.np)
            valid[valid] = (db.pday[post[valid]]<t)&(db.index[post[valid]]>=0)
            idx = db.index[post[valid]]
            f[pre+'visits'] = db.cnt(l.q[i][valid], f['r_unday'][idx])
        r = db.inc.until(t)
        f['in_recent'] = db.cnt(db.inc.q[r], np.exp((db.inc.d[r]-t)/210))

    def snapshot(self, db, t, ids):
        f = {}
        self.content(db,t,f)
        self.answers(db,t,f)
        self.activity(db,t,f)
        self.graph(db,t,f)
        ii = db.index[ids]
        out = pd.DataFrame({k:v[ii].astype('float32') for k,v in f.items()})
        out['id'] = ids
        return out
