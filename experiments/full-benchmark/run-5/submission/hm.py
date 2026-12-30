"""Weekly fashion demand and customer continuation models."""
from common import *
import gc
D=Data('hm'); C=pl.col
U='customer_id'; A='article_id'; P='price'; T='day'; B='product_code'; G='product_type_no'; S='section_no'; L='colour_group_code'; DE='department_no'
PATH=Path('/work/hm_val' if VAL else '/work/hm_fit');PATH.mkdir(exist_ok=True)
DAY=pd.Timedelta('1d')

def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def agg(df,key,prefix,exprs):
    z=df.group_by(key).agg(exprs)
    return z.rename({c:prefix+c for c in z.columns if c!=key})

def load():
    global people,articles,transactions,userdays,artdays
    people=D.scan('customer').sort(U).select([U,C('age').cast(pl.Float32),C('FN').fill_null(0).cast(pl.Int8),C('Active').fill_null(0).cast(pl.Int8),
        C('club_member_status').replace_strict({'ACTIVE':1,'PRE-CREATE':2,'LEFT CLUB':3},default=0,return_dtype=pl.Int8).alias('club'),
        C('fashion_news_frequency').replace_strict({'NONE':1,'Regularly':2,'Monthly':3},default=0,return_dtype=pl.Int8).alias('news'),
        pl.len().over('postal_code').alias('pops'),C('age').mean().over('postal_code').cast(pl.Float32).alias('pareaage')]).collect()
    articles=D.scan('article').sort(A).select([A,B,G,S,L,DE,'graphical_appearance_no','perceived_colour_value_id','perceived_colour_master_id','index_group_no','garment_group_no',
        C(A).rank('ordinal').over(B).alias('variant'),pl.len().over(B).alias('variants'),pl.len().over('prod_name').alias('styles'),pl.len().over(G).alias('types'),pl.len().over(DE).alias('deptfreq'),
        C('detail_desc').str.len_chars().alias('desclen'),C('prod_name').str.len_chars().alias('namelen'),
        *[C('detail_desc').str.contains('(?i)'+s).cast(pl.Int8).alias('attr'+str(i)) for i,s in enumerate(['cotton','stretch','long sleeve','knit','wool','soft','denim','jersey','sleeveless','short sleeve','leather','lyocell','ribbed','warm','print'])],
        *[(C('index_group_no')==i).cast(pl.Int8).alias('ix'+str(i)) for i in [1,2,3,4,26]],
        (C(L)==9).cast(pl.Int8).alias('black')]).collect()
    transactions=D.scan('transactions','t_dat').select([U,A,(D.cut-C('t_dat')).dt.total_days().cast(pl.Int16).alias(T),
        (C('price')*59000).round(0).cast(pl.Float32).alias(P), (C('sales_channel_id')-1).cast(pl.Int8).alias('online')]).drop_nulls().collect()
    log('loaded',transactions.shape)
    # Paid price in cents. Compute a regular-price proxy from transaction
    # history, never from a future item record.
    transactions=transactions.with_columns(((C(P)%100)!=99).cast(pl.Int8).alias('offer'),(1-C('online')).alias('store'))
    ad=transactions.group_by(A,T).agg([pl.len().alias('n'),C('online').sum().alias('on'),C('store').sum().alias('off'),
        C(P).sum().alias('rev'),(C(P)*C('online')).sum().alias('onrev'),(C(P)*C('store')).sum().alias('offrev'),
        C(P).max().alias('high'),C(P).min().alias('low'),C(P).mean().alias('unit'),C('offer').sum().alias('noffer'),C(U).n_unique().alias('nusers')]).sort(A,T,descending=[False,True])
    ad=ad.with_columns(C('high').cum_max().over(A).alias('full'),C('n').cum_sum().over(A).alias('itotal'),C(T).max().over(A).alias('launched'))
    artdays=ad
    log('item days',ad.shape)
    days=transactions.group_by(U,T).agg([pl.len().alias('size'),C(A).n_unique().alias('distinct'),C(P).sum().alias('spent'),C(P).mean().alias('avgp'),
        C('online').sum().alias('online'),C('store').sum().alias('store'),C('online').max().alias('anyweb'),C('store').max().alias('anyshop'),C('offer').mean().alias('disc')]).sort(U,T,descending=[False,True])
    days=days.with_columns(
        (C('size')-C('distinct')).alias('dupes'),(C(T).shift(1).over(U)-C(T)).alias('gap'),C('size').cum_sum().over(U).alias('cum'),C(T).cum_count().over(U).alias('freq'),(C('online')/C('size')).cast(pl.Float32).alias('onrate'))
    userdays=days.with_columns([(C('gap')<=k).cast(pl.Int8).alias('short'+str(k)) for k in (3,7,14,30)]+[(C('gap')%7==0).cast(pl.Int8).alias('sameweekday')])
    log('user days',days.shape)

def week_info(t):
    h=transactions.filter((C(T)>=t)&(C(T)<t+7))
    w=h.join(artdays.filter((C(T)>=t)&(C(T)<t+7)).select(A,T,'n','itotal','launched','full'),on=[A,T]).join(userdays.filter((C(T)>=t)&(C(T)<t+7)).select(U,T,'freq','size','dupes','gap','spent'),on=[U,T])
    w=w.join(people.select(U,'age','Active','pops'),on=U).join(articles.select(A,B,G,S,L,DE,'variant','variants','black','ix1','ix2','ix3','ix4','ix26','desclen'),on=A)
    w=w.with_columns([(C('launched')-C(T)).alias('itemage'),(C('launched')-C(T)<7).cast(pl.Int8).alias('new'),(C(P)/C('full')).alias('paidratio'),(C(P)<.75*C('full')).cast(pl.Int8).alias('sale'),
            (C('freq')<2).cast(pl.Int8).alias('newuser'),(C('freq')>=10).cast(pl.Int8).alias('loyal'),
            (C('n')+1).log().alias('pop'),C('itotal').log().alias('logpop'),(C('dupes')>0).cast(pl.Int8).alias('dup'),(C(T)-t).alias('lag')])
    return w

def userfeat(t,w):
    d=userdays.filter(C(T)>=t).join(w.select(U).unique(),on=U,how='semi').with_columns((C(T)-t).alias('lag'))
    lag=C('lag')
    # History of shopping days, intervals and channel transitions
    e=[pl.len().alias('days'),lag.min().alias('last'),lag.max().alias('first'),(lag.max()-lag.min()).alias('span'),
        (lag//7).n_unique().alias('weeks'),(lag//30).n_unique().alias('months'),
        *stats('size distinct spent online store dupes anyweb anyshop','sum'),
        *stats('size spent online store dupes onrate gap avgp','max std last'),
        *stats('size spent online store dupes onrate gap avgp disc short3 short7 short14 short30 sameweekday','mean'),
        *stats('gap spent','min median'),(lag<7).sum().alias('thisdays'),lag.filter(lag>=7).min().alias('lastbefore'),
        *[lag.filter(C(q)>0).min().alias('last'+q) for q in ['anyshop','anyweb','dupes']],
        *[(-lag/k).exp().sum().alias('exp'+str(k)) for k in [3.,14.,60.,180.]],
        ((lag>=7)&(lag<14)).sum().alias('prevdays'),((lag>=28)&(lag<35)).sum().alias('monthly'),
        ((lag>=7)&(lag<14)).any().alias('prev'),((lag>=14)&(lag<21)).any().alias('prev2'),
        (C('gap')-7).abs().min().alias('cycle'), ((C('gap')>=5)&(C('gap')<=9)).sum().alias('weekly')]
    for k in [14,28,60,91,180]:
        m=lag<k
        e.extend([m.sum().alias('days'+str(k)),(lag.filter(m)//7).n_unique().alias('weeks'+str(k))])
        for c in ['size','spent','online','store']:
            e.append(C(c).filter(m).sum().alias(c+str(k)))
        if k in [28,91]:e+= [C('gap').filter(m).mean().alias('gap'+str(k)),C('short7').filter(m).sum().alias('short'+str(k))]
    z=agg(d,U,'',e)
    ae=stats('price offer online n full pop logpop itemage paidratio sale variant variants black ix1 ix2 ix3 ix4 ix26 new desclen product_code','mean')
    ae+=stats('price paidratio pop itemage product_code','max min std')
    ae+=stats('price article_id product_code product_type_no department_no section_no colour_group_code','n_unique')
    ae+=stats('price online offer sale new','sum')+[pl.len().alias('count'),(C('itemage')<=1).sum().alias('launch'),
          C(P).filter(C('online')>0).sum().alias('onspend'),(C('age')-30).abs().first().alias('age30')]
    recent=agg(w,U,'w',ae)
    z=z.join(recent,on=U).join(people,on=U)
    # How different is this basket from the same person's earlier purchases?
    z=z.with_columns([(C('wcount')-C('warticle_id_n_unique')).alias('repeat'),(C('wcount')-C('wproduct_code_n_unique')).alias('repeatstyle'),
        (C('wprice_mean')/C('avgp_mean')).alias('relative'),(C('wprice_mean')-C('avgp_mean')).alias('dp'),(C('wonline_mean')-C('onrate_mean')).alias('dchannel'),
        (C('days')/(C('first')+10)).alias('intensity'),(C('wcount')/C('size_sum')).alias('frac'), (C('weeks')/(C('months')+1)).alias('consistency'),
        (C('online_sum')/C('size_sum')).alias('webshare'),((C('anyshop_sum')>0)&(C('anyweb_sum')>0)).alias('both'),
        (C('wprice_sum')/C('spent_sum')).alias('spendshare'),((C('spent_sum')-C('wprice_sum'))/(C('days')-C('thisdays')+1)).alias('priorspend'),
        (C('spent_sum')/C('size_sum')).alias('unit'),(C('gap_last')/C('gap_mean')).alias('gapdev'),(C('days28')/C('days')).alias('f28'),(C('days91')/C('days')).alias('f91'),
        (C('days28')/(C('days91')+2)).alias('f2891'),(C('anyweb_sum')*C('anyshop_sum')).alias('mix'),(C('dupes_sum')/C('size_sum')).alias('dupshare'),
        (C('wprice_sum')/C('thisdays')).alias('avgspend')])
    if t:
        y=userdays.filter((C(T)<t)&(C(T)>=t-7)).select(U).unique().with_columns(pl.lit(0).alias('y'))
        z=z.join(y,on=U,how='left').with_columns(C('y').fill_null(1))
    return z

def itemfeat(t,w):
    d=artdays.filter(C(T)>=t).with_columns((C(T)-t).alias('lag'))
    lag=C('lag')
    e=[lag.max().alias('age'),lag.min().alias('last'),pl.len().alias('days'),
        *stats('n rev on off noffer onrev offrev','sum'),*stats('n rev on off unit high','max last'),*stats('unit high','min'),
        *[lag.filter(C(q)>0).min().alias('last'+q) for q in ['off','on','noffer']],
        *[lag.filter(C(q)>0).max().alias('first'+q) for q in ['off','on']]]
    z=agg(d,A,'',e).join(articles,on=A)
    r=d.filter(lag<91)
    # channel-specific recent trend features
    ex=[]
    for k in [2,3,5,7,10,14,21,28,56,91]:
        m=lag<k
        ex.append(m.sum().alias('days'+str(k)))
        for c in ['n','rev','on','off','onrev','offrev','noffer']:
            ex.append(C(c).filter(m).sum().alias(c+str(k)))
        if k in [7,14,28]:
            for c in ['n','on','off']:
                ex.append(C(c).filter(m).max().alias(c+'max'+str(k)))
            ex.extend([C('unit').filter(m).std().alias('pstd'+str(k)),C('high').filter(m).max().alias('high'+str(k)),
                      *[(m&(C(c)>0)).sum().alias(c+'days'+str(k)) for c in ['on','off']]])
    for i in range(10):
        for c in ['on','off','rev']:
            ex.append(C(c).filter(lag==i).sum().alias(c+'lag'+str(i)))
    for k in [1.5,4.,10.,25.]:
        decay=(-lag/k).exp()
        for c in ['rev','on','off']:
            ex.append((C(c)*decay).sum().alias(c+'exp'+str(k)))
    z=z.join(agg(r,A,'',ex),on=A,how='left')
    audience=agg(w,A,'w',stats('price age Active online offer freq newuser loyal size spent dup paidratio sale pops gap','mean')+stats('price age freq size','std')+stats('price','n_unique min max median')+[C(U).n_unique().alias('customers')])
    z=z.join(audience,on=A,how='left')
    cols=[]
    for k in ['2','3','7','14','28','91','_sum']:
        cols.extend([(C('rev'+k)/C('n'+k).clip(1,None)).alias('p'+k),(C('noffer'+k)/C('n'+k).clip(1,None)).alias('o'+k),
                     (C('on'+k)/C('n'+k).clip(1,None)).alias('web'+k)])
        if k in ['7','28','_sum']:
            for c in ['on','off']:cols.append((C(c+'rev'+k)/C(c+k).clip(1,None)).alias(c+'p'+k))
    for c in ['rev','on','off','n']:
        for a,b in [('2','7'),('3','7'),('7','14'),('7','28'),('14','28'),('28','91')]:
            cols.append((C(c+a)/(C(c+b)+1)).alias(c+'ratio'+a+'_'+b))
    z=z.with_columns(cols+[(C('days')/(C('age')+1)).alias('hit'), (C('n7')/C('wcustomers')).alias('duprate'),
                            (C('n_sum')/(C('age')+1)).alias('speed'),(C('n7')/C('days7').clip(1,None)).alias('speed7'),
                            (C('n7')/(C('age')+1).clip(1,7)).alias('newrate'),(C('age')-C('firston')).alias('onstart'),(C('age')-C('firstoff')).alias('offstart')])
    z=z.with_columns((C('p7')/C('high_max')).alias('discount7'),(C('p28')/C('high_max')).alias('discount28'),(C('p7')/(C('p28')+1)).alias('pricedelta'),(C('web7')-C('web28')).alias('shift'))
    # color-variant and category/department momentum
    rel=[]
    for g in [B,G,S,DE,L]:
        for a,b in [('3','7'),('7','14'),('7','28')]:
            rel.append((C('rev'+a).sum().over(g)/(C('rev'+b).sum().over(g)+1)).alias(g+'trend'+a+b))
        rel.append((C('n7').sum().over(g)/(C('n28').sum().over(g)+1)).alias(g+'moment'))
    z=z.with_columns(rel+[C(c).sum().over(B).alias(c+'prod') for c in ['n7','n3','n28','on7','off7','n_sum']]+[(C('n7')>0).sum().over(B).alias('ncolors'),C('age').max().over(B).alias('prodage'),C('high_max').max().over(B).alias('prodprice')])
    z=z.with_columns((C('n7')/(C('n7prod')+1)).alias('prodfrac'),(C('prodage')-C('age')).alias('variantlag'),
             (C('age')-C('age').mean().over(DE)).alias('reldate'),(C('n7')/(C('n7').mean().over(G)+1)).alias('relpop'))
    if t:
        labels=artdays.filter((C(T)<t)&(C(T)>=t-7)).group_by(A).agg(C('rev').sum().alias('y'))
        z=z.join(labels,on=A,how='left').with_columns(C('y').fill_null(0))
    return z

USTEPS=[0]+[7*j for j in range(1,38)]+[7*j+3 for j in range(1,8)]
ISTEPS=[0]+[7*j for j in range(1,50)]+[7*j+3 for j in range(1,38)]

def save(z,key,t):
    z=z.sort(key).cast({k:pl.Float32 for k in z.columns if k!=key})
    z.write_parquet(PATH/f'{key}_{t}.parquet',compression='lz4')

def features():
    import hmplus
    load()
    tx,d=hmplus.prepare(userdays,artdays,transactions,people,articles)
    for t in sorted(set(USTEPS+ISTEPS)):
        w=week_info(t)
        if t in USTEPS:
            x=userfeat(t,w);save(x,U,t)
            plus=hmplus.features(t,tx,d)
            plus.write_parquet(PATH/f'plus_{t}.parquet',compression='lz4')
        if t in ISTEPS:
            z=itemfeat(t,w);save(z,A,t)
        log('snapshot',t,z.shape)

if __name__=='__main__':
    if '--cached' not in sys.argv:
        features()
        del transactions,userdays,artdays,articles,people
        gc.collect()
    if '--features' not in sys.argv:
        from hmfit import train
        train(D,PATH,USTEPS,ISTEPS)
