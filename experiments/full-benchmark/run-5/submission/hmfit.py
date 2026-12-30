from common import *
import gc

def load(path,steps,key):
    isitem=key=='article_id'
    data=[]; ws=[]; origins=[]; train_ids=[]
    for t in sorted(steps):
        x=pl.read_parquet(path/f'{key}_{t}.parquet')
        if isitem:x=x.filter(pl.col('last')<35)
        else:x=x.join(pl.read_parquet(path/f'plus_{t}.parquet'),on=key,how='left',maintain_order='left')
        if t==0:
            ids=x[key].to_numpy()
            z=x.drop(key)
        else:
            data.append(x.drop(key))
            origins.append(np.full(len(x),t,np.int32))
            train_ids.append(x[key].to_numpy())
            ws.append(np.full(len(x),.58+.42*np.exp(-t/90),dtype=np.float32))
    x=pl.concat(data,rechunk=False)
    y=x['y'].to_numpy()
    log('training',key,x.shape,y.mean())
    return x.drop('y'),y,np.concatenate(ws),z,ids,np.concatenate(origins),np.concatenate(train_ids)

def user(x,y,w,z,ev):
    rounds=[130,210,310]
    px=xgb(x,y,z,weight=w,num_round=rounds[-1],rounds_out=rounds,max_depth=7,min_child_weight=120,eta=.073,show=True)
    for i,p in zip(rounds,px):ev(p,f'xgb{i}')
    p1=px[1]
    base=x.columns[:x.columns.index('avgspend')+1]
    p2=lgb(x.select(base),y,z.select(base),weight=w,n_estimators=285,learning_rate=.063,num_leaves=40,min_child_samples=550,max_bin=100,show=True)
    ev(p2,'lightgbm')
    return .71*p1+.29*p2

def scaling(df):
    # smooth local price, recent sales benchmark and approximate volume
    v=lambda k:df[k].to_numpy()
    unit=np.maximum((v('rev14')+v('unit_last')*2)/(v('n14')+2),25)
    baseline=(.53*v('rev7')+.28*(7/3)*v('rev3')+.14*v('rev14')*.5+.05*v('rev28')*.25)
    return unit, baseline

def item(x,y,w,z,ev):
    u,b=scaling(x); zu,zb=scaling(z)
    log('item scale',u.mean(),b.mean())
    # Robust log residuals in units of the item's price. Protect against
    # stockouts, accommodate the zero spike and retain sensitivity to hits.
    def inv(p):return np.maximum(np.exp(p)*(zb+zu*.65)-zu*.65,0)/59000
    label=np.log((y+u*.65)/(b+u*.65))
    weights=w*(.5+b/4000)**.46
    r=[150,270,400]
    p=xgb(x,label,z,reg=True,weight=weights,num_round=r[-1],rounds_out=r,max_depth=7,min_child_weight=130,eta=.068,show=True)
    for i,v in zip(r,p):ev(inv(v),'xgb'+str(i))
    p1=inv(p[-1])
    p2=inv(lgb(x,label,z,reg=True,weight=weights,n_estimators=400,learning_rate=.063,num_leaves=51,min_child_samples=450,show=True))
    ev(p2,'lgb')
    # Direct prediction in log units
    y2=np.log1p(y/u)
    p3=np.maximum(np.expm1(lgb(x,y2,z,reg=True,weight=weights,n_estimators=400,learning_rate=.067,num_leaves=45,min_child_samples=370,seed=50)),0)*zu/59000
    ev(p3,'direct')
    pp=.42*p1+.37*p2+.21*p3
    for a in [.85,.95,1,1.05,1.15]:ev(pp*a,str(a))
    return pp

def train(D,path,usteps,isteps):
    if '--task' not in sys.argv or 'item-sales' in sys.argv:
        import hmnet
        cnn=hmnet.fit(D,n_models=3)
        gc.collect()
        hmnet.torch.cuda.empty_cache()
    for task,key,steps,fn in [('item-sales','article_id',isteps,item),('user-churn','customer_id',usteps,user)]:
        if '--task' in sys.argv and task!=sys.argv[sys.argv.index('--task')+1]:continue
        x,y,w,z,ids,origin,train_ids=load(path,steps,key)
        reg=task=='item-sales'
        index=pd.Index(ids).get_indexer(D.query(task)[key])
        def extract(p):
            return np.where(index>=0,p[index],0 if reg else .82)
        def ev(p,msg):
            if VAL:
                truth=D.labels(task,'val').iloc[:,-1]
                pred=extract(p)
                log(msg,task,(mae if reg else auc)(truth,pred),float(pred.mean()))
        pred=fn(x,y,w,z,ev)
        if reg:
            pred=.55*pred+.45*cnn[ids]
        else:
            import history_net
            keymap,db=history_net.fashion(D)
            ti=history_net.positions(keymap,train_ids,origin)
            zi=history_net.positions(keymap,ids,np.zeros(len(z),np.int32))
            seq=history_net.fit(x,y[:,None],z,w,ti,zi,db,n=2,epochs=7).ravel()
            ev(seq,'sequence')
            pred=.65*pred+.35*seq
        D.output(task,extract(pred),reg)
        del x,y,w,z
        gc.collect()
