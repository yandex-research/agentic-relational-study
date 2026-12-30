"""Per-user, per-post and per-question point-in-time features for user-badge."""
import numpy as np
import pandas as pd
from data import sub, day, HORIZON

NEVER = 9999.
VIEW = ['Popular Question', 'Notable Question', 'Famous Question']
SCORE = ['Nice Question', 'Good Question', 'Great Question', 'Favorite Question', 'Stellar Question',
         'Nice Answer', 'Good Answer', 'Great Answer', 'Necromancer', 'Revival', 'Enlightened',
         'Populist', 'Guru', 'Self-Learner', 'Lifejacket']
B_ACTIVE = ['Supporter', 'Autobiographer', 'Informed', 'Editor', 'Scholar', 'Commentator', 'Critic',
            'Enthusiast', 'Custodian', 'Promoter', 'Excavator', 'Citizen Patrol', 'Organizer',
            'Benefactor', 'Caucus', 'Constituent', 'Quorum', 'Civic Duty', 'Cleanup', 'Fanatic']


def clean_window(b):
    # Election badges, discontinued Tumbleweed, and one-off bulk retroactive
    # awards aren't representative of the next ordinary 91-day period.
    return ~(np.isin(b.b, ['Caucus','Constituent','Tumbleweed']) |
             ((b.b=='Yearling') & (b.d >= day('2019-11-13')) & (b.d < day('2019-11-15'))) |
             (np.isin(b.b, ['Announcer','Booster','Publicist']) & (b.d >= day('2019-12-12')) & (b.d < day('2019-12-14'))))


def labels(db, date):
    t = day(date)
    assert t + HORIZON <= db.end
    n = np.searchsorted(db.users.d, t, side='right')
    b = db.badges
    b = sub(b, (b.d>t) & (b.d<=t+HORIZON) & (b.u>=0) & (b.u<n))

    def flag(which):
        return (np.bincount(b.u[which], minlength=n)>0).astype(np.int8)

    y = {'raw':flag(slice(None)), 'all':flag(clean_window(b))}
    b = sub(b, clean_window(b))
    group = {'view':VIEW,'year':['Yearling'],'score':SCORE,'bio':['Autobiographer'],
             'student':['Student'],'teacher':['Teacher'],'support':['Supporter']}
    for key, names in group.items():
        y[key] = flag(np.isin(b.b,names))
    y['other'] = flag(~np.isin(b.b,sum(group.values(),[])))
    return pd.DataFrame(y)


def eqname(b):
    return b.lower().replace(' ','_')


def bc(n, k, v=None):
    return np.bincount(k, weights=v, minlength=n)[:n].astype(np.float32)


def hi(n, k, v, default=0.):
    a = np.full(n+1, default, np.float32)
    np.maximum.at(a,k,v)
    return a[:n]


def lo(n, k, v, default=NEVER):
    a = np.full(n+1, default, np.float32)
    np.minimum.at(a,k,v)
    return a[:n]


def valid(k,n):
    return (k>=0) & (k<n)


def at(a,k,fill=-1):
    ok = valid(k,len(a))
    return np.where(ok, a[np.where(ok,k,0)], fill)


class Features:
    def __init__(self, snap):
        self.s = snap
        self.t = snap.t
        self.n = len(snap.users.d)
        self.m = len(snap.posts.d)
        self.age = self.t-snap.users.d
        self.age_p = self.t-snap.posts.d
        self.x = {}
        self.qf = {}
        self.au = []  # non-badge events driven by the user
        self.av = []  # inbound votes and other reactions
        self.own = np.where(valid(snap.posts.u,self.n),snap.posts.u,self.n)

    def cnt(self,k,v=None):
        return bc(self.n,k,v)

    def last(self,k,v):
        return lo(self.n,k,v)

    def max(self,k,v):
        return hi(self.n,k,v)

    def events(self, name, k, dt, windows=(), full=False, days=False):
        """k = user, dt = days since event. k==n is an unknown owner."""
        n, x = self.n, self.x
        x[name] = self.cnt(k)
        last = x[name+'_last'] = self.last(k,dt)
        for w in windows:
            x[f'{name}_{w}'] = self.cnt(k[dt<w])
        if full:
            first = x[name+'_first'] = self.max(k,dt)
            x[name+'_delay'] = np.where(first>0,self.age-first,NEVER)
            x[name+'_span'] = np.maximum(0,first-last)
            x[name+'_intensity'] = x[name]/(14+first)
            x[name+'_ew'] = self.cnt(k,1/(1+dt/30))
            x[name+'_mean'] = self.cnt(k,dt)/np.maximum(x[name],1)
        if days:
            ix = np.unique((k.astype('int64')<<14)+np.ceil(dt).astype('int64'))
            uk, ud = ix>>14, ix%16384
            x[name+'_days'] = self.cnt(uk)
            for w in [30,91,365]:
                x[f'{name}_days{w}'] = self.cnt(uk[ud<=w])
            x[name+'_dayw'] = self.cnt(uk,(1+ud/30)**(-1.3))
            x[name+'_mos'] = self.cnt(np.unique((uk<<10)+ud//30)>>10)
            ii = np.nonzero(np.diff(uk,prepend=-1))[0]
            for j in [1,3,9]:
                ix = ii[ii+j<len(uk)]
                ix = ix[uk[ix]==uk[ix+j]]
                x[f'{name}_back{j}'] = self.last(uk[ix],ud[ix+j])
                if j==1:
                    x[name+'_gap'] = self.last(uk[ix],ud[ix+j]-ud[ix])
            if full:
                x[name+'_cycle'] = x[name+'_span']/np.maximum(x[name+'_days']-1,1)
                x[name+'_overdue'] = (1+last)/(x[name+'_cycle']+7)

    def profile_badges(self):
        x,n,t = self.x,self.n,self.t
        u = self.s.users
        x['u_age'] = self.age
        x['u_year'] = np.full(n,(t-day('2015-01-01'))/365.25)
        for key, a in vars(u).items():
            if key!='d': x['u_'+key] = a
        x['u_seage'] = self.age + u.net_age
        x['u_fields'] = (u.bio>0).astype(int)+(u.loc>0)+(u.url>0)
        x['u_new_regime'] = u.d >= day('2020-04-14')
        b = self.s.badges
        b = sub(b,valid(b.u,n))
        dt = t-b.d
        self.events('b_total',b.u,dt,[1,7,30,91,182,365,730],True,True)
        kinds = [*B_ACTIVE,*VIEW,*SCORE,'Student','Teacher','Yearling','Tumbleweed','Curious','Announcer','tag']
        unique = np.zeros(n, dtype=np.int16)
        for name in kinds:
            mask = b.b==name
            key = 'b_'+eqname(name)
            x[key] = self.cnt(b.u[mask])
            unique += x[key]>0
            if name in B_ACTIVE[:10]+VIEW+SCORE[:1]+['Student','Teacher','Yearling','Tumbleweed','Curious','Nice Answer']:
                x[key+'_last'] = self.last(b.u[mask],dt[mask])
            if name in VIEW+['Yearling']:
                x[key+'_first'] = self.max(b.u[mask],dt[mask])
        x['b_unique'] = unique
        for cls in [1,2]: x[f'b_medal{cls}'] = self.cnt(b.u[b.cl==cls])
        for key, names in [('b_action',B_ACTIVE), ('b_view',VIEW), ('b_score',SCORE),
                           ('b_basic',B_ACTIVE[:8]+['Student','Teacher'])]:
            keep = np.isin(b.b,names)
            self.events(key,b.u[keep],dt[keep],[30,91,365], key=='b_action')
        x['b_remaining'] = sum((x['b_'+eqname(name)]==0).astype(int) for name in B_ACTIVE[:6]+['Student','Teacher'])
        for key in ['autobiographer','supporter','informed']:
            x['b_'+key+'_delay'] = np.where(x['b_'+key]>0,self.age-x['b_'+key+'_last'],NEVER)
        x['u_bio_ready'] = (u.bio>0) & (x['b_autobiographer']==0)
        x['u_bio_removed'] = (u.bio==0) & (x['b_autobiographer']>0)
        x['u_bio_regime'] = x['u_bio_ready'] & x['u_new_regime']
        x['u_bio_nofields'] = x['u_bio_ready'] & (x['u_fields']==1)
        x['u_bio_fresh'] = x['u_bio_ready'] & (u.newacct>0)
        self.badge_actions = (b.u[np.isin(b.b,B_ACTIVE)], dt[np.isin(b.b,B_ACTIVE)])

    def activity(self):
        x,n,m,t = self.x,self.n,self.m,self.t
        p,c,h,v = self.s.posts,self.s.comments,self.s.history,self.s.votes
        ou = self.own
        agep = self.age_p
        self.au.append((ou,agep))
        for key,mask in [('a_post',p.kind>0),('a_q',p.kind==1),('a_ans',p.kind==2)]:
            self.events(key,ou[mask],agep[mask],[7,30,91,365],True, key=='a_post')
            x[key+'_chars'] = self.cnt(ou[mask],p.body[mask])/np.maximum(x[key],1)
        x['a_qa_ratio'] = (x['a_ans']+.1)/(.1+x['a_q'])
        x['a_self_ans'] = self.cnt(ou[(p.kind==2)&(ou==at(ou,p.parent))])
        # Comments on own post / others' posts / questions asked by others.
        c = sub(c,valid(c.u,n))
        cd = t-c.d
        self.au.append((c.u,cd))
        self.events('a_comment',c.u,cd,[7,30,91,365],True,True)
        x['a_comm_len'] = self.cnt(c.u,c.len)/np.maximum(1,x['a_comment'])
        x['a_mention'] = self.cnt(c.u,c.mention)
        notown = at(ou,c.p)!=c.u
        thread = at(ou,at(p.q,c.p))!=c.u
        for nm,mask in [('a_com_else',notown&thread),('a_com_own',~notown),('a_com_thread',notown&~thread)]:
            self.events(nm,c.u[mask],cd[mask],[91])
        x['a_com_else_first'] = self.max(c.u[notown&thread],cd[notown&thread])
        x['a_com_near'] = (x['a_comment']>=7)&(x['b_commentator']==0)
        # PostHistory: de-duplicate same user's title, body, tags changes
        h = sub(h,valid(h.u,n)&(h.u>0)&(h.k>3))
        keep = np.r_[True, (np.diff(h.p)!=0)|(np.diff(h.u)!=0)|(np.diff(h.d)!=0)]
        h = sub(h,keep)
        hd = t-h.d
        self.au.append((h.u,hd))
        self.events('a_hist',h.u,hd,[7,30,91,365],True)
        edits = (h.k<=9)
        own = at(ou,h.p)==h.u
        for nm,mask in [('a_edit',edits&own),('a_edit_else',edits&~own),('a_other_hist',~edits)]:
            self.events(nm,h.u[mask],hd[mask],[91])
        # Suggested edits approved on posts by other users (+2)
        appr = self.s.history
        appr = appr.p[(appr.k==24)&valid(appr.p,m)]
        x['a_approved_proxy'] = self.cnt(h.u[edits&~own&np.isin(h.p,appr)])
        # The owner of a question casts its accept vote.
        accept = sub(v,(v.k==1)&valid(v.p,m))
        uid = at(ou,p.parent[accept.p],n)
        self.au.append((uid,t-accept.d))
        self.events('a_accept',uid,t-accept.d,[91,365])
        x['a_accept_2'] = self.cnt(uid[uid!=ou[accept.p]])
        spend = (v.k==8)&valid(v.u,n)
        self.au.append((v.u[spend],t-v.d[spend]))
        self.events('a_bounty',v.u[spend],t-v.d[spend])
        people = lambda a: np.concatenate([k for k,_ in a])
        times = lambda a: np.concatenate([v for _,v in a])
        self.events('a_direct',people(self.au),times(self.au),[1,3,7,14,30,60,91,182,365,730],True,True)
        self.au.append(self.badge_actions)
        self.events('a_all',people(self.au),times(self.au),[1,3,7,14,30,60,91,182,365,730],True,True)
        x['a_join_last'] = np.minimum(x['a_all_last'],self.age)
        x['a_freq'] = x['a_all_days']/(self.age+60)
        x['a_last_frac'] = x['a_join_last']/(self.age+1)
        x['a_after_join'] = self.age-x['a_join_last']
        x['a_perday'] = x['a_all']/np.maximum(1,x['a_all_days'])
        x['a_basic_left'] = x['b_remaining']/(x['a_join_last']+10)
        for w in [30,91,365]:
            x[f'a_frac{w}'] = x[f'a_all_{w}']/np.maximum(1,x['a_all'])

    def votes(self):
        x,n,m,t = self.x,self.n,self.m,self.t
        p,v = self.s.posts,self.s.votes
        ou = self.own
        v = sub(v,valid(v.p,m))
        self.v = v
        vp = v.p
        uid = ou[vp]
        vd = t-v.d
        up = v.k==2
        for nm,mask in [('r_up',up),('r_upq',up&(p.kind[vp]==1)),('r_upa',up&(p.kind[vp]==2)),
                        ('r_dn',v.k==3), ('r_won',v.k==1),('r_award',v.k==9), ('r_v16',v.k==16)]:
            self.events(nm,uid[mask],vd[mask],[7,30,91,365,730] if nm.startswith('r_up') else [91],nm=='r_up',nm=='r_up')
        good = up|(v.k==1)
        self.av.append((uid[good],vd[good]))
        x['r_first_good'] = self.max(uid[good],vd[good])
        x['r_first_two'] = self.max(uid[vd<at(x['r_first_good'],uid)],vd[vd<at(x['r_first_good'],uid)])
        for w in [7,30,90]:
            late = up & (v.d-p.d[vp]>=w)
            self.events('r_late'+str(w),uid[late],vd[late],[91,365])
        x['r_gain'] = self.cnt(uid[(vd==0)&up])*10+self.cnt(uid[(vd==0)&(v.k==1)])*15
        self.up = bc(m,vp[up])
        self.dn = bc(m,vp[v.k==3])
        self.score = self.up-self.dn
        self.acc = bc(m,vp[v.k==1])
        self.vlast = lo(m,vp[up],vd[up])
        self.vrecent = bc(m,vp[up&(vd<365)])
        self.vlate = bc(m,vp[up & (v.d-p.d[vp]>=14)])
        self.vtoday = bc(m,vp[up & (vd==0)])
        for nm,k in [('q',1),('a',2)]:
            mask = p.kind==k
            x['r_top'+nm] = self.max(ou[mask],self.score[mask])
            x['r_neg'+nm] = self.cnt(ou[mask&(self.score<0)])
            x['r_pos'+nm] = self.cnt(ou[mask&(self.score>0)])
            x['r_ratio'+nm] = x['r_up'+nm]/np.maximum(x['a_q' if k==1 else 'a_ans'],1)
        x['r_accept_ratio'] = x['r_won']/np.maximum(x['a_ans'],1)

    def reputation(self):
        x = self.x
        # Mid-Nov 2019: question upvotes went from +5 to +10 retroactively.
        qrate = 10 if self.t >= day('2019-11-15') else 5
        rep = qrate*x['r_upq']+10*x['r_upa']-2*x['r_dn']+15*x['r_won']+2*x['a_accept_2']
        x['r_rep'] = rep
        x['r_rep2'] = rep2 = rep+2*x['a_approved_proxy']-50*x['a_bounty']+50*x['r_award']
        x['r_velocity'] = rep/(self.age+90)
        x['r_recent'] = x['r_up_91']*10+15*x['r_won_91']
        # Evidence of having the +100 association bonus: was able to
        # upvote, or comment on another thread, very early.
        supp = x['b_supporter_last']
        x['r_assoc'] = assoc = ((supp<NEVER)&(supp>x['r_first_good']))|(x['a_com_else_first']>x['r_first_good'])
        x['r_assoc2'] = ((supp<NEVER)&(supp>x['r_first_two']))|(x['a_com_else_first']>x['r_first_two'])
        x['r_earlyvote'] = (x['b_supporter_delay']<=1)
        x['r_can_vote'] = (x['b_supporter']==0)&((rep>=14)|assoc)
        x['r_can_vote_new'] = (x['b_supporter']==0)&(rep>=14)&(rep-x['r_gain']<14)
        x['r_scholar_now'] = (x['b_scholar']==0)&(x['a_accept_last']==0)
        yr = x['b_yearling']
        ann = self.s.users.d.astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970+yr.astype(int)+1
        leap = lambda y: y//4-y//100+y//400
        mo = self.s.users.d.astype('datetime64[D]').astype('datetime64[M]').astype(int)%12
        a = ann-(mo<2)
        delay = 365*(yr+1) + leap(a)-leap(a-yr-1) - self.age
        eligible = delay<HORIZON
        x['r_delay'] = delay
        x['r_eligible'] = eligible
        x['r_anniv'] = anniversary = eligible & (delay>0)
        x['r_floor'] = 200*yr
        gap = rep-200*yr
        x['r_gap0'] = gap
        for key, g in [('base',gap),('edit',rep2-200*yr)]:
            # User can be at either 100 or 200 (mod 200) of inferred
            # on-site rep, depending on association bonus.
            x[f'r_{key}gap'] = np.where(eligible,g,-9999)
            dist = np.where(g<100,100,200)-g
            x[f'r_{key}dist'] = np.where(eligible,dist,9999)
            x[f'r_{key}next'] = np.where(eligible&(g>=0)&(g<200),dist,9999)
            x[f'r_{key}near'] = near = eligible & (dist>0)&(dist<=10)
            x[f'r_{key}two'] = eligible & (dist>0)&(dist<=20)
            x[f'r_{key}ready'] = anniversary & (g>=100)
            x[f'r_{key}today'] = eligible & (((g>=100)&(g-x['r_gain']<100))|((g>=200)&(g-x['r_gain']<200)))
            rate = .7*x['r_up_365']+.3*x['r_up_91']*4
            x[f'r_{key}strength'] = np.where(eligible&(dist>0), (1+rate)/(np.ceil(dist/10)**2+0.2),0)
        x['r_anniv_gap'] = np.where(anniversary,gap,-9999)
        x['r_assoc_near'] = x['r_basenear'] & (assoc|(gap>=190)|(yr>0))
        x['r_skip'] = eligible & (gap>100) & (yr==0) & (delay<-2)
        x['r_yr_num'] = np.where(x['r_basenear'],self.cnt(self.own),0)
        x['r_above'] = eligible & (gap>=90)

    def thresholds(self):
        x,p,m = self.x,self.s.posts,self.m
        ou = self.own
        q,a = p.kind==1,p.kind==2
        late = p.d-at(p.d,p.parent,self.t)
        # Revival: first answer that reaches score >=2, to a question
        # that was at least 30 days old on the answer date.
        passed = a&(self.score>=2)
        revive = a&(late>=30)&(at(bc(m,p.parent[passed]),p.parent,1)==0)
        x['s_rev_candidate'] = self.cnt(ou[revive])
        x['s_nec_candidate'] = self.cnt(ou[a&(late>=60)])
        self.score_chance = np.zeros(m,bool)
        self.urgent = np.zeros(m,bool)
        opportunities = []
        for nm,thr,mask,bd in [
          ('student',1,q,'student'), ('teacher',1,a,'teacher'),
          ('niceq',10,q,'nice_question'),('nicea',10,a,'nice_answer'),
          ('goodq',25,q,'good_question'),('gooda',25,a,'good_answer'),
          ('great',100,q|a,''),('rev',2,revive,''),('necro',5,a&(late>=60),'necromancer'),
          ('guru',40,a&(self.acc>0),'guru')]:
            key = 's_'+nm
            if thr==1:
                mask = mask & (at(x['b_'+bd],ou,1)==0)
            miss = thr-self.score
            if bd:
                x[key+'_over'] = self.cnt(ou[mask&(miss<=0)])-x['b_'+bd] if thr>1 else self.cnt(ou[mask&(miss<=0)])
            now = mask & (miss<=0) & (miss+self.vtoday>0)
            one = mask&(miss==1)
            two = mask&(miss==2)
            self.urgent |= now
            self.score_chance |= one
            if nm in ['guru','great']: continue
            x[key+'_one'] = self.cnt(ou[one])
            x[key+'_two'] = self.cnt(ou[two])
            x[key+'_last'] = self.last(ou[one],self.age_p[one])
            x[key+'_vote'] = self.last(ou[one],self.vlast[one])
            x[key+'_rate'] = self.cnt(ou[one],self.vrecent[one])
            x[key+'_late'] = self.cnt(ou[one],self.vlate[one])
            if thr>=5:
                x[key+'_close'] = self.cnt(ou[mask&(miss>0)&(miss<=4)])
            opportunities.append(one|two)
        mask = self.score_chance
        x['s_one'] = self.cnt(ou[mask])
        x['s_opps'] = self.cnt(ou[np.logical_or.reduce(opportunities)])
        x['s_today'] = self.cnt(ou[self.urgent])
        x['s_strength'] = self.cnt(ou[mask],(.5+self.vrecent[mask])/(1+np.minimum(self.age_p[mask],self.vlast[mask])/365))
        x['s_ten'] = self.cnt(ou[(q|a)&(self.score==9)])
        x['s_hi'] = self.cnt(ou[mask&(self.score>=4)])
        x['s_hirate'] = self.cnt(ou[mask&(self.score>=4)],self.vrecent[mask&(self.score>=4)])
        x['s_voted_recent'] = self.cnt(ou[mask&(self.vlast<91)])
        well = q&(self.score>0)
        uq = np.unique((ou[well].astype('int64')<<16)+np.floor(p.d[well]).astype('int64'))
        x['s_ask_days'] = self.cnt(uq>>16)
        x['s_almost_curious'] = (x['s_ask_days']>=4)&(x['b_curious']==0)

    def reactions(self):
        x,n,m,t = self.x,self.n,self.m,self.t
        p,c,h,l = self.s.posts,self.s.comments,self.s.history,self.s.links
        ou = self.own
        # Responses and reactions to the user's posts, and to their
        # contributions which are a single hop away from the question.
        ap = np.where((p.kind==2)&valid(p.parent,m))[0]
        qp = p.parent[ap]
        respond = ou[ap]!=ou[qp]
        self.events('i_answers',ou[qp],self.age_p[ap],[7,30,91,365],True)
        self.events('i_replies',ou[qp[respond]],self.age_p[ap[respond]],[30,91])
        self.av.append((ou[qp[respond]],self.age_p[ap[respond]]))
        self.events('i_new',ou[qp[(self.age_p[ap]<30)&(p.d[ap]>p.d[qp]+30)]],
                    self.age_p[ap[(self.age_p[ap]<30)&(p.d[ap]>p.d[qp]+30)]])
        comm = valid(c.p,m) & (at(ou,c.p)!=c.u)
        who,dt = ou[c.p[comm]], t-c.d[comm]
        self.events('i_comment',who,dt,[7,30,91,365])
        self.av.append((who,dt))
        edit = valid(h.p,m) & (at(ou,h.p)!=h.u) & (h.k>=4)&(h.k<=9)
        who,dt = ou[h.p[edit]],t-h.d[edit]
        self.events('i_edit',who,dt,[30,91])
        self.av.append((who,dt))
        for k,key in [(10,'closed'),(50,'bumped'),(25,'tweet')]:
            mask = (h.k==k)&valid(h.p,m)
            self.events('i_'+key,ou[h.p[mask]],t-h.d[mask])
        for key,posts in [('to',l.rel),('from',l.p)]:
            i = valid(posts,m)
            self.events('i_link'+key,ou[posts[i]],t-l.d[i],[91])
            if key=='to': self.av.append((ou[posts[i]],t-l.d[i]))
        self.events('i_all',np.concatenate([a for a,_ in self.av]),np.concatenate([a for _,a in self.av]),
                    [3,7,30,91,182,365,730],True,True)
        x['i_since_action'] = x['a_all_last']-x['i_all_last']
        x['i_ans_after'] = (x['i_replies_last'] < x['a_all_last'])&(x['b_scholar']==0)
        x['i_com_after'] = (x['i_comment_last'] < x['a_all_last'])&(x['b_editor']==0)
        x['i_last_any'] = np.minimum.reduce([x['b_total_last'],x['i_all_last'],x['a_join_last']])
        x['i_ans_rate'] = x['i_answers']/np.maximum(x['a_q'],1)

    def question(self):
        """Construct an auxiliary, one row per thread, table, and aggregate
        thread statistics back to the questioner."""
        x,n,m,t = self.x,self.n,self.m,self.t
        p,v,c,h,l = self.s.posts,self.v,self.s.comments,self.s.history,self.s.links
        agetp,ou = self.age_p,self.own
        questions = np.flatnonzero(p.kind==1)
        nq = len(questions)
        q_to_index = np.full(m,nq,np.int32)
        q_to_index[questions] = np.arange(nq)
        pqi = at(q_to_index,p.q,nq)
        qu = self.qu = ou[questions]
        self.qids = questions
        f = self.qf
        ag = f['age'] = agetp[questions]
        # Body and title features.
        for col in ['title','body','wordmath','maths','code','img','link','bold','quote','thanks','pars','qmarks',
                    'ntags','quest','how','compare','stat','model','ml','soft','number','personal','tspecial',
                    'tagsoft','tagml','tagtheory','tagstat']:
            f[col] = getattr(p,col)[questions]
        f['up'] = self.up[questions]
        f['dn'] = self.dn[questions]
        f['score'] = self.score[questions]
        f['up_last'] = self.vlast[questions]
        f['late_up'] = self.vlate[questions]
        f['close'] = self.score_chance[questions]
        aq = np.flatnonzero((p.kind==2)&(pqi<nq))
        aqidx = pqi[aq]
        for col,mask in [('ans',np.ones(len(aq),bool)),('positive',self.score[aq]>0),('accepted',self.acc[aq]>0),
                         ('ans_late',p.d[aq]-p.d[p.parent[aq]]>14),('self',ou[aq]==qu[aqidx])]:
            f[col] = bc(nq,aqidx[mask])
        f['ans_last'] = lo(nq,aqidx,agetp[aq])
        f['ans_first'] = hi(nq,aqidx,agetp[aq])
        f['ans_after'] = np.where(f['ans']>0,ag-f['ans_first'],NEVER)
        for col,arr in [('achars',p.body),('amaths',p.maths),('acode',p.code),('alink',p.link),('aup',self.up),
                        ('adn',self.dn),('ascore',self.score),('alate',self.vlate),('arecent',self.vrecent),
                        ('arepu',at(x['r_rep'],ou,0)),('aexpert',at(x['a_ans'],ou,0))]:
            f[col+'_max'] = hi(nq,aqidx,arr[aq])
            if col in ['aup','achars','adn']:
                f[col] = bc(nq,aqidx,arr[aq])
        f['aup_last'] = lo(nq,aqidx,self.vlast[aq])
        f['ups'] = f['up']+f['aup']
        v_all = (v.k==2)&(pqi[v.p]<nq)
        vp = v.p[v_all]
        vd = t-v.d[v_all]
        vqi = pqi[vp]
        vlag = ag[vqi]-vd
        f['first'] = hi(nq,vqi,vd)
        f['last'] = lo(nq,vqi,vd)
        f['span'] = np.maximum(0,f['first']-f['last'])
        f['week_up'] = bc(nq,vqi[vlag<7])
        f['early'] = bc(nq,vqi[vlag<2])
        f['au_early'] = bc(nq,vqi[(p.kind[vp]==2)&(vlag<2)])
        f['late'] = bc(nq,vqi[vlag>=7])
        f['late_rate'] = f['late']/(ag+60)*365
        f['late_any'] = f['late']>0
        f['late_a'] = bc(nq,vqi[(p.kind[vp]==2)&(vlag>=7)])
        f['delay'] = np.maximum(0,ag-f['last'])
        f['lagfrac'] = f['delay']/(ag+1)
        for w in [30,91,182,365,730]:
            f[f'v{w}'] = bc(nq,vqi[vd<w])
            f[f'l{w}'] = bc(nq,vqi[vlag>=w])
            f[f'late{w}'] = bc(nq,vqi[(vd<w)&(vlag>=7)])
        f['v_ew'] = bc(nq,vqi,1/(1+vd/180))
        f['late_ew'] = bc(nq,vqi,(vlag>=7)/(1+vd/180))
        f['mean_lag'] = bc(nq,vqi,vlag)/np.maximum(f['ups'],1)
        f['unique_days'] = bc(nq,np.unique((vqi.astype(np.int64)<<16)+vd.astype('int64'))>>16)
        # Activity on the thread by other users, including flags for votes
        # arriving well after the initial burst of activity.
        ci = at(pqi,c.p,nq)
        cq = at(p.kind,c.p)==1
        cm = (ci<nq)&(at(qu,ci)==c.u)
        for col,mask in [('cm_all',ci<nq),('cm_own',cm),('cm_q',cq),('cm_a',~cq)]:
            f[col] = bc(nq,ci[mask])
        f['cm_last'] = lo(nq,ci,t-c.d)
        hh = at(pqi,h.p,nq)
        edit = (h.k>=4)&(h.k<=9)
        for col,mask in [('edit',edit),('edit_self',edit&(at(qu,hh)==h.u)),('edit_q',edit&(at(p.kind,h.p)==1)),
                         ('tweet',h.k==25),('bump',h.k==50),('closed',h.k==10),('reopen',h.k==11),('hnq',h.k==52)]:
            f[col] = bc(nq,hh[mask])
        f['edit_last'] = lo(nq,hh[edit],t-h.d[edit])
        for col,idx in [('lin',l.rel), ('lout',l.p)]:
            ix = at(pqi,idx,nq)
            f[col] = bc(nq,ix)
            f[col+'_dup'] = bc(nq,ix[l.k==3])
            f[col+'_last'] = lo(nq,ix,t-l.d)
        f['acc_last'] = lo(nq,pqi[v.p[v.k==1]],t-v.d[v.k==1])
        f['bnty'] = bc(nq,pqi[v.p[v.k==8]])
        f['v16'] = bc(nq,pqi[v.p[v.k==16]])
        f['late_last'] = lo(nq,vqi[vlag>=7],vd[vlag>=7])
        qacts = np.concatenate([ci[~cm],hh[edit],aqidx,at(pqi,l.rel,nq)])
        dacts = np.concatenate([t-c.d[~cm],t-h.d[edit],agetp[aq],t-l.d])
        f['other_last'] = lo(nq,qacts,dacts)
        f['other_late'] = bc(nq,qacts[at(ag,qacts)-dacts>=14])
        f['other_recent'] = bc(nq,qacts[dacts<180])
        f['last_any'] = np.minimum(f['last'],f['other_last'])
        f['last_anylag'] = np.maximum(0,ag-f['last_any'])
        f['any'] = f['ans']>0
        f['up_answered'] = (f['ans']>0)&(f['ups']>=1)
        f['mature'] = (ag>=90)&(f['ups']>=2)
        f['activity'] = f['late']+f['other_late']*.4+np.minimum(f['week_up'],4)*.25
        for w in [91,365,730,1460]:
            f[f'aged{w}'] = ag>=w
        # Simple total and maximum exposure proxies.
        f['exposure'] = np.minimum(ag/365,3)**.65 * (1+np.minimum(4,f['week_up']))**.5*(1+np.minimum(f['ans'],2)*.5)
        f['views'] = f['exposure'] + np.minimum(f['late'],10) + .25*np.minimum(f['other_late'],5)
        f['strong'] = f['views']>4
        f['stronger'] = f['views']>7
        f['strongest'] = f['views']>13
        self.thread_aggregates()

    def thread_aggregates(self):
        x,qu,f = self.x,self.qu,self.qf
        qs = x['a_q']
        cnt = np.maximum(1,qs)
        for col in ['title','body','wordmath','maths','code','img','link','bold','quote','thanks','pars','qmarks',
                    'ntags','quest','how','compare','stat','model','ml','soft','personal','tspecial','tagsoft',
                    'tagml','tagtheory','tagstat','acode_max','alink_max','achars','delay','lagfrac','ans_after',
                    'late_rate','views']:
            x['q_mean_'+col] = self.cnt(qu,f[col])/cnt
        for col in ['ans','positive','accepted','ans_late','any','up_answered','mature','self','aup','adn','ups',
                    'early','week_up','late','late_any','late_a','v91','v365','l91','l365','late91','late365','late730',
                    'v_ew','late_ew','unique_days','cm_all','cm_own','cm_a','edit','bump','closed','lin','lout',
                    'lin_dup','lout_dup','bnty','other_late','other_recent','aged91','aged365','aged730','aged1460',
                    'exposure','activity','views','strong','stronger','strongest']:
            x['q_sum_'+col] = self.cnt(qu,f[col])
        for col in ['age','ans','aup','aup_max','late','ups','early','week_up','late_a','v365','late365','l91','l365',
                    'delay','lagfrac','cm_all','edit','lin','other_late','views','activity','exposure','aexpert_max','achars_max']:
            x['q_max_'+col] = self.max(qu,f[col])
        for col in ['age','last','late_last','edit_last','aup_last','other_last','last_any','cm_last','ans_after']:
            x['q_min_'+col] = self.last(qu,f[col])
        x['q_total_age'] = self.cnt(qu,f['age'])
        x['q_avg_age'] = x['q_total_age']/cnt
        for col in ['any','ups','late','early','late_any','late365','accepted','other_late']:
            x['q_rate_'+col] = x['q_sum_'+col]/cnt
        x['q_rate_v'] = x['q_sum_late']*365/(x['q_total_age']+91)
        x['q_rate_v2'] = x['q_sum_late365']*365/(self.cnt(qu,np.minimum(f['age'],365))+91)
        for key,bd in [('p','popular_question'),('n','notable_question'),('f','famous_question')]:
            seen = x['b_'+bd]
            last,first = x['b_'+bd+'_last'], x['b_'+bd+'_first']
            prev = {'p':qs,'n':x['b_popular_question'],'f':x['b_notable_question']}[key]
            x['v_'+key+'_miss'] = prev-seen
            x['v_'+key+'_rate'] = seen/np.maximum(prev,1)
            x['v_'+key+'_start'] = np.where(seen>0,x['a_q_first']-first,NEVER)
            x['v_'+key+'_gap'] = np.where(seen>0,x['a_q_last']-last,NEVER)
            x['v_'+key+'_ratio'] = np.where(seen>0,(last+1)/(1+np.maximum(0,x['a_q_first']-first)),0)
            x['v_'+key+'_wait'] = np.where((prev>seen)&(prev>0), x['a_q_first'] if key=='p' else x['b_popular_question_last' if key=='n' else 'b_notable_question_last'],NEVER)
        x['v_np_delay'] = np.where(x['b_notable_question']>0,x['b_popular_question_last']-x['b_notable_question_last'],0)
        x['v_bucket'] = np.where(x['b_famous_question']>=qs,3,np.where(x['b_notable_question']>=qs,2,np.where(x['b_popular_question']>=qs,1,0)))
        x['v_slots'] = 3*qs-x['b_view']
        for col in ['late_any','aged365','up_answered','strong','stronger','strongest']:
            x['v_rem_'+col] = x['q_sum_'+col] - x['b_popular_question']
        for col in ['ups','late','views','late365','v_ew','activity','exposure']:
            x['v_rel_'+col] = x['q_sum_'+col]/(x['b_view']+1)
            x['v_other_'+col] = x['q_sum_'+col]-x['q_max_'+col] if 'q_max_'+col in x else x['q_sum_'+col]-self.max(qu,f[col])
        x['v_nonfamous'] = qs-x['b_famous_question']
        x['v_nonnotable'] = qs-x['b_notable_question']

    def build(self):
        self.profile_badges()
        self.activity()
        self.votes()
        self.reputation()
        self.thresholds()
        self.reactions()
        self.question()
        return self

    def df(self):
        return pd.DataFrame({k:np.asarray(v,np.float32) for k,v in self.x.items()})

    def qdf(self):
        return pd.DataFrame({k:np.asarray(v,np.float32) for k,v in self.qf.items()})
