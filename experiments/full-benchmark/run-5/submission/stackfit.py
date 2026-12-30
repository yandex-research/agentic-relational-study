from common import *
import gc

def load(path,steps,task):
    kind='user';key='UserId'
    target={'user-engagement':'yeng','user-badge':'ybd'}[task]
    ex='usrex'
    def read(t):
        a=pl.read_parquet(path/f'{kind}_{t}.parquet')
        return a.join(pl.read_parquet(path/f'{ex}_{t}.parquet'),on=key,how='left',maintain_order='left')
    z=read(0)
    ids=z[key].to_numpy()
    z=z.drop(key)
    sets=[]; wt=[];ys=[]
    for t in sorted(steps[1:]):
        a=read(t)
        if task=='user-engagement':a=a.filter(pl.col('partn')>0)
        elif task=='user-badge':
            a=a.filter(pl.col('age').is_not_null())
            # Modest negative downsampling, uniform across attributes
            a=a.filter((pl.col(target)>0)|(pl.col(key).hash(seed=SEED+t)%100<40))
        if task=='user-badge':
            w=(.38+.62*np.exp(-t/540)) if not (pd.Timestamp('2019-08-20')<=cut-pd.Timedelta(t,'d')<=pd.Timestamp('2019-11-14')) else .23
        else:w=.56+.44*np.exp(-t/600)
        sets.append(a.select(z.columns))
        ys.append(a[target].to_numpy());wt.append(np.full(len(a),w,np.float32))
    x=pl.concat(sets,rechunk=False)
    y=np.concatenate(ys)
    weight=np.concatenate(wt)
    log('training',task,x.shape,float(y.mean()))
    return x,y,weight,z,ids

def tr_clf(x,y,w,z,ev,task):
    preds=[]
    r=[100,180,270,375]
    pp=xgb(x,y,z,weight=w,num_round=r[-1],rounds_out=r,max_depth=6,eta=.070,min_child_weight=36,show=True)
    for i,p in zip(r,pp): ev(p,i)
    preds.append(pp[3] if task=='user-badge' else pp[1]);del pp
    log(task,'finished xgb')
    # compact view for two of the ensemble members
    cols=x.columns[:x.columns.index('registered')]
    p=cat(x.select(cols),y,z.select(cols),weight=w,iterations=405,learning_rate=.087,depth=7,l2_leaf_reg=4,show=True)
    ev(p,'cat');preds.append(p)
    log(task,'finished cat')
    p=lgb(x.select(cols),y,z.select(cols),weight=w,n_estimators=270,num_leaves=40,min_child_samples=240,learning_rate=.063,show=True)
    ev(p,'lgb');preds.append(p)
    log(task,'finished lgb')
    import dense
    p=dense.fit(x,y,z,weight=w,seeds=2,epochs=10)
    ev(p,'net');preds.append(p)
    pred=np.average(preds,axis=0,weights=[.42,.21,.17,.20])
    if task=='user-badge':
        # Undo case-control subsampling.
        pred=pred*.4/(1-pred*.6)
    return pred

def train(D,path,steps):
    global cut
    cut=D.cut
    for task,col in [('user-engagement','OwnerUserId'),('user-badge','UserId'),('post-votes','PostId')]:
        if '--task' in sys.argv and task!=sys.argv[sys.argv.index('--task')+1]:continue
        if task=='post-votes':
            import votehistory
            x,y,z,ids=votehistory.load(D,path,steps)
        else:
            x,y,w,z,ids=load(path,steps,task)
        index=pd.Index(ids).get_indexer(D.query(task)[col])
        def extract(p):
            return np.where(index>=0,p[index],0.)
        def ev(p,msg):
            if VAL:
                truth=D.labels(task,'val').iloc[:,-1]
                pred=extract(p)
                log(msg,task,(mae if task=='post-votes' else auc)(truth,pred),float(pred.mean()))
        if task=='post-votes':pred=votehistory.predict(x,y,z,ev)
        else:pred=tr_clf(x,y,w,z,ev,task)
        D.output(task,extract(pred),reg=task=='post-votes')
        del x,y,z,pred
        gc.collect()
