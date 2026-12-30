from common import *
import gc

def load(path,steps,task):
    user=task.startswith('user')
    key='customer_id' if user else 'product_id'
    data=[]; ws=[]; origin=[]
    for t in sorted(steps):
        if user and t not in steps[:10]+[136,227]:continue
        a=pl.read_parquet(path/f'{key}_{t}.parquet')
        if task!='item-churn':
            plus=pl.read_parquet(path/f'plus_{key}_{t}.parquet')
            a=a.join(plus,on=key,how='left',maintain_order='left')
        if t==0:
            z=a;ids=a[key].to_numpy()
            continue
        if not user:
            if task=='item-churn':a=a.filter(pl.col('n91')>0)
            else:a=a.filter(pl.col('count')>0)
        data.append(a)
        origin.append(np.full(len(a),t,dtype=np.int32))
        ws.append(np.full(len(a),.31+.69*np.exp(-(t-91)/340),dtype='float32'))
    x=pl.concat(data,rechunk=False)
    count=x['count'].to_numpy()
    y=x['ltv'].to_numpy() if user else count
    x=x.select(z.columns)
    log('training',task,x.shape,count.mean())
    return x,y,count,np.concatenate(ws),z,ids,np.concatenate(origin)

def churn(x,count,w,z,ev,task):
    y=(count==0).astype(np.int32)
    r=[120,225,370,510]
    pp=xgb(x,y,z,weight=w,num_round=r[-1],rounds_out=r,max_depth=7,min_child_weight=85,eta=.073,show=True)
    for i,p in zip(r,pp):ev(p,f'xgb{i}')
    pred=pp[-1]
    if task=='item-churn':
        plgb=lgb(x,y,z,weight=w,num_leaves=45,min_child_samples=240,n_estimators=380,learning_rate=.066,max_bin=100,show=True)
        ev(plgb,'lgb')
        import dense
        nn=dense.fit(x,y,z,weight=w,seeds=2,epochs=8)
        ev(nn,'network')
        pred=.36*pred+.31*plgb+.33*nn
    return pred

def item(x,y,w,z,ev,launches):
    def baseline(a):
        v=lambda k:a[k].fill_null(0).to_numpy()
        base=.42*v('n91')+.21*v('n182')/2+.24*v('n30')*3+.13*v('e60')*1.5
        return np.maximum(1,base+.43)
    b=baseline(x);bz=baseline(z)
    price=z['price'].to_numpy()
    def convert(pp,scale=1):return np.maximum(1,np.round(pp*scale))*price
    rw=w*(b**.43)*(x['price'].to_numpy().clip(6,70)/15)**.33
    target=np.log(y/b)
    px=xgb(x,target,z,reg=True,weight=rw,num_round=440,max_depth=7,min_child_weight=85,eta=.063,show=True)
    p1=np.exp(px)*bz
    ev(convert(p1),'xgb')
    # Different decay mix, and a neural median with a small smooth L1 region.
    def baseline2(a):
        g=lambda k:a[k].fill_null(0).to_numpy()
        base=.25*g('n91')+.15*g('n365')/4+.14*g('n14')*6+.33*g('e60')*1.5+.13*g('e20')*4.5
        return np.maximum(1,base+.55)
    py=xgb(x,np.log(y/baseline2(x)),z,reg=True,weight=rw,num_round=610,max_depth=6,min_child_weight=55,eta=.060,colsample_bytree=.66,subsample=.75,seed=5)
    p2=np.exp(py)*baseline2(z)
    ev(convert(p2),'xgb2')
    import dense
    out=dense.fit(x,target,z,weight=rw,loss='smooth',seeds=3,epochs=8)
    p3=np.exp(out.clip(-5,7))*bz
    ev(convert(p3),'network')
    p=.33*p1+.31*p2+.36*p3
    # A small high-demand context improves the upper tail. Choose the
    # context by *past* popularity, then apply to the active catalog.
    from tfm import filter_features,pfn
    weights=(np.clip(b,0,150)**.98*w).astype('float64')
    sample=np.random.default_rng(SEED+43).choice(len(y),size=40000,replace=False,p=weights/weights.sum())
    h=x[sample].to_pandas()
    cols=filter_features(h,target[sample],100,True)
    active=np.where(bz>=3)[0]
    r=pfn(h[cols],target[sample],z[active].select(list(cols)),reg=True,n=3,cache=True)
    amount=.33*np.minimum(1,.02+.12*bz[active])
    p[active]=(1-amount)*p[active]+amount*np.exp(r.clip(-5,5))*bz[active]
    # Back off to the general forecaster when combining launch forecasts.
    cold,coldpred=launches
    pos=pd.Index(z['product_id'].to_numpy()).get_indexer(cold)
    p[pos]=.22*p[pos]+.78*coldpred
    # Partial correction for declining traffic on mature titles. New
    # releases have their own launch curve and get no such adjustment.
    mature=z['first'].fill_null(0).to_numpy()>=30
    return convert(p,np.where(mature,.895,1.))

# Ordinal LTV model. The first output is also a second churn forecast.
LEVELS=np.asarray([0,2,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,30,35,40,45,50,60,70,80,90,100,120,145,170,200,250,300,400,500,700,1000,1500,2500,4000],dtype=np.float32)
def median(p):
    # interpolate between thresholds at the half-mass crossing
    k=(p>.5).sum(axis=1).clip(1,len(LEVELS)-1)
    ix=np.arange(len(p))
    a,b=p[ix,k-1],p[ix,k]
    res=LEVELS[k-1]+((a-.5)/(a-b).clip(1e-6)).clip(0,1)*(LEVELS[k]-LEVELS[k-1])
    return np.where(p[:,0]>.5,res,0)

def user(x,y,count,w,z,ev1,ev2,D,path,origin):
    p1=churn(x,count,w,z,ev1,'user-churn')
    def see(p,msg):
        ev1(1-p[:,0],msg);ev2(median(p),msg)
    import dense
    import history_net
    targets=y[:,None]>LEVELS[None,:]
    net=dense.fit(x,targets,z,weight=w,seeds=3,epochs=10,evalfn=see)
    key,base=history_net.books(D,path)
    # For each entity, gather the last 32 reviews visible at that row's
    # prediction time. The key is chronological within each reader.
    ti=history_net.positions(key,x['customer_id'].to_numpy(),origin)
    zi=history_net.positions(key,z['customer_id'].to_numpy(),np.zeros(len(z),np.int32))
    seq=history_net.fit(x,targets,z,w,ti,zi,base,n=2,epochs=9,callback=see if VAL else None)
    dist=.58*seq+.42*net
    p2=1-dist[:,0]
    ev1(p2,'dnn');ev2(median(dist),'dnn')
    churnp=.45*p1+.55*p2
    nonzero=(1-churnp-.042).clip(.01,1)
    calibrated=dist*(nonzero/dist[:,0].clip(.01))[:,None]
    return churnp,median(calibrated)

def train(D,path,steps):
    for task in ['item-churn','item-ltv','user-churn']:
        if '--task' in sys.argv and task!=sys.argv[sys.argv.index('--task')+1]:continue
        if task=='item-ltv':
            import launch
            launches=launch.predict(D,path,steps)
        x,y,count,w,z,ids,origin=load(path,steps,task)
        key='product_id' if task.startswith('item') else 'customer_id'
        def make_eval(name):
            index=pd.Index(ids).get_indexer(D.query(name)[key])
            reg=name.endswith('ltv')
            if VAL:truth=D.labels(name,'val').iloc[:,-1]
            def ev(p,msg):
                values=np.where(index>=0,p[index],0 if reg else .6)
                if VAL:log(msg,name,(mae if reg else auc)(truth,values),float(values.mean()))
                if msg=='final':D.output(name,values,reg)
            return ev
        ev=make_eval(task)
        if task=='item-churn':p=churn(x,count,w,z,ev,task)
        if task=='item-ltv':p=item(x,y,w,z,ev,launches)
        if task=='user-churn':
            ev2=make_eval('user-ltv')
            p,ltv=user(x,y,count,w,z,ev,ev2,D,path,origin)
            ev2(ltv,'final')
        ev(p,'final')
        del x,z,y,w,count,p
        gc.collect()
