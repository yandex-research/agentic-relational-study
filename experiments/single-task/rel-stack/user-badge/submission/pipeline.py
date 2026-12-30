"""One end-to-end temporal split. No access to queries is needed here."""
from collections import defaultdict
import gc
import time
import numpy as np
import pandas as pd
from data import Database, day, HORIZON, dates, VAL, TEST
from features import Features, labels, bc, VIEW
import engagement
import language
import traffic
import votemodel


class Store:
    def __init__(self, cutoff, back=20):
        if cutoff==TEST:
            # Include the observed RelBench validation period when refitting.
            self.schedule = dates(back+1,VAL)+[TEST]
        else:
            assert day(cutoff)+HORIZON <= day(TEST)
            self.schedule = dates(back+1,cutoff)
        self.cutoff=cutoff
        self.train=self.schedule[:-1]
        self.tables=defaultdict(dict)

    def load(self,what,d,cols=None):
        a=self.tables[what][d]
        return a if cols is None else a.loc[:,cols]

    def prepare(self):
        start = time.monotonic()
        cutoff = self.cutoff
        def log(*args):print('%.1fs' % (time.monotonic()-start),*args,flush=True)
        db = Database(cutoff)
        log('loaded DB through', cutoff)
        pf=engagement.profiles(cutoff)
        for d in self.schedule:
            s=db.asof(d)
            a=Features(s).build()
            x=a.df(); q=a.qdf()
            q['qid'],q['qu']=a.qids,a.qu
            del a
            self.tables['x'][d]=x
            self.tables['q'][d]=q
            self.tables['eng'][d]=pd.concat([engagement.extra(s,x),pf.iloc[:len(x)]],axis=1)
            if d!=cutoff:
                assert day(d)+HORIZON<=day(cutoff)
                y=labels(db,d)
                # Separate targets are used to learn conditional hazards.
                self.tables['y'][d]=y
                self.tables['aux'][d]=engagement.aux(s,db)
                b=db.badges
                sel=(b.d>day(d))&(b.d<=day(d)+HORIZON)
                self.tables['milestones'][d]=pd.DataFrame({bd:bc(len(y),b.u[sel&(b.b==bd)])>0 for bd in VIEW})
            log(d, 'user and thread features', x.shape, q.shape)
            del x,q,s
            gc.collect()
        lang=language.profile(cutoff,self.load('x',cutoff))
        for d in self.schedule:
            self.tables['lang'][d]=lang.iloc[:len(self.load('x',d))]
        log('user text')
        qlang=language.threads(cutoff,self.load('q',cutoff),self.load('x',cutoff))
        log('question text')
        tr,periods=traffic.build(self.schedule,self.load,db,qlang)
        del periods
        self.tables['tr']=dict(zip(self.schedule,tr))
        log('question traffic features')
        gc.collect()
        vp=votemodel.build(self.schedule,self.load,db,qlang)
        self.tables['vp']=dict(zip(self.schedule,vp))
        self.qlang = qlang
        log('vote exposure features')
        gc.collect()
        return self


def components(x,y):
    """The union of these three labels is exactly the cleaned target.

    V: view milestones for questions that could already exist at t.
    P: reputation/score milestones including Student and Teacher on returning
       posters of the corresponding type.
    A: badges linked to user actions, incl. first participation and profile.
    """
    v = (x.a_q>0)&(y['view']>0)
    p = (x.a_post>0)&((y.year>0)|(y.score>0)|((x.a_q>0)&(y.student>0))|((x.a_ans>0)&(y.teacher>0)))
    a = (y.support>0)|(y.other>0)|(y.bio>0)|((x.a_q==0)&((y.student>0)|(y['view']>0)))|((x.a_ans==0)&(y.teacher>0))|((x.a_post==0)&(y['all']>0))
    assert np.all((a|v|p)==y['all'])
    return pd.DataFrame({'a':a,'p':p,'v':v,'pv':p|v,'all':y['all']}).astype('int8')
