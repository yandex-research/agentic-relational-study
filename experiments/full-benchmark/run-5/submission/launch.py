"""Prior demand for related releases, particularly for catalog cold starts."""
from common import *
C=pl.col; A='product_id'; B='writer'

def catalog(D):
    desc=C('description').fill_null('').str.to_lowercase()
    title=C('title').str.to_lowercase()
    genre=C('category').list.get(1,null_on_oob=True).str.replace_all('&amp;','&').fill_null('')
    area=C('category').list.get(2,null_on_oob=True).str.replace_all('&amp;','&').fill_null('')
    book=D.scan('product').select([A,genre.alias('kind'),area.alias('area'),C('brand').str.to_lowercase().str.replace_all('&amp;','&').str.replace("^visit amazon's ",'').str.replace(' page$','').str.replace_all('[^a-z0-9]','').alias(B),
        desc.str.extract_all('\\b20[01][0-9]\\b').list.max().cast(pl.Float32).alias('descyear'),
        desc.str.count_matches('best ?sell').alias('bestsellers'),desc.str.count_matches('[0-9]').alias('numbers'),
        *[title.str.contains(word).alias('title'+str(i)) for i,word in enumerate(['edition','novel','series','trilogy','mystery','romance','book ','volume','thriller','[0-9]',r'\(.*\)','paperback','hardcover','by ','illustrated','chronicles','collection','box','guide','workbook'])],
        *[desc.str.contains(word).alias('desc'+str(i)) for i,word in enumerate(['new york times','#1','millions?|copies|worldwide','wall street journal|usa today','international|translated|languages','award|prize','acclaim|critical','author','series','novel','fiction','follow.up|sequel|installment|anticipated','first book|debut','bestselling author','amazon','kindle','readers','volume|edition','illustrated','by the author','thriller','published|publisher'])],
        (C('price')*100).round().mod(100).alias('pricecode'),(C('price')*100).round().mod(10).alias('rounding')
    ]).collect().sort(A)
    return book

def releases(r,t):
    # Count sales in age-of-title bins, fully observed up to the snapshot
    h=r.filter(C('day')>=t)
    d=h.group_by(A).agg((C('day').max()-t).alias('age'),pl.len().alias('all'),
        *[(C('day').max()-C('day')<k).sum().alias('init'+str(k)) for k in [10,30,91,365]],
        *[(C('day')-t<k).sum().alias('tail'+str(k)) for k in [30,180,365]],
        C('verified').mean().alias('ver'))
    return d

def extra(book,h,t,cut):
    a=book.select(A,B,'kind','area').join(h,on=A,how='left').sort(A)
    a=a.with_columns((C('age')<=900).fill_null(False).alias('young'),(C('age').is_not_null()).alias('known'),(C('init91')>=15).fill_null(False).alias('hit'))
    # Broad imprint and genre neighborhoods
    b=a.select([A]+[C(k).mean().over(gr).alias('catalog'+k+str(j)) for j,gr in enumerate(['kind','area',C(A)//12,C(A)//120]) for k in ['known','young','age','hit','init91','all','tail365']])
    known=a.filter(C('known')).sort([B,'init91',A],descending=[False,True,False])
    features=[]
    for k in ['init10','init30','init91','init365','all','tail30','tail180','tail365']:
        features.extend([C(k).max().alias(k+'max'),C(k).mean().alias(k+'avg'),C(k).head(3).mean().alias(k+'top3'),(C(k)+1).log().mean().alias(k+'log')])
    for k in ['init91','age','ver','tail365','all']:
        features.extend([C(k).first().alias(k+'best'),C(k).get(1,null_on_oob=True).alias(k+'second'),C(k).median().alias(k+'med'),C(k).sort_by('age').first().alias(k+'last')])
    for th in [2,10,40,120,500]:
        features.extend([(C('init91')>=th).mean().alias('frac'+str(th)),C('age').filter(C('init91')>=th).min().alias('since'+str(th))])
    for k in [180,365,730,1460]:
        sel=C('age').is_between(15,k)
        features.extend([sel.sum().alias('published'+str(k)),C('init91').filter(sel).median().alias('med'+str(k)),C('init91').filter(sel).max().alias('mx'+str(k)),C('init91').filter(sel).mean().alias('avg'+str(k))])
    for k in [365.,730.]:
        features.extend([((C('init91')+2)*(-C('age')/k).exp()).max().alias('wtmax'+str(int(k))),
                 (C('init91').mul((-C('age')/k).exp()).sum()/((-C('age')/k).exp().sum()+.1)).alias('wtavg'+str(int(k)))])
    features.extend([C('ver').mean().alias('vmean'),C('tail365').sum().alias('volume'),pl.len().alias('priorbooks')])
    b1=known.group_by(B).agg(features)
    b2=known.group_by(B,'kind').agg(pl.len().alias('samegenre'),C('init91').max().alias('genrebest'),C('init91').median().alias('genremed'),C('tail365').sum().alias('genrevolume'))
    z=book.join(b,on=A).join(b1,on=B,how='left').join(b2,on=[B,'kind'],how='left').drop(B,'area','kind')
    year=(cut-pd.Timedelta(int(t),'d')).year
    z=z.with_columns((C('descyear')-year).alias('datediff'),(C('init91max')/(C('init91avg')+1)).alias('concentration'),(C('volume')/(C('priorbooks')+1)).alias('typical'),(C('init91max')/(C('allmax')+1)).alias('peakiness'))
    return z.drop('descyear').cast({c:pl.Float32 for c in z.columns if c not in [A,'descyear']})

def prepare(D,path,steps):
    # Separate panel of cold starts. In historical snapshots we have labels
    # for newly reviewed titles. At the final snapshot score every item with
    # no review yet, using the same fixed rule and no knowledge of queries.
    r=pl.read_parquet(path/'reviews.parquet',columns=[A,'day','verified'])
    book=catalog(D)
    frames=[]
    for t in steps:
        base=pl.read_parquet(path/f'product_id_{t}.parquet').filter(C('n').is_null())
        keep=base.columns[:base.columns.index('topic13')+1]
        keep.extend(k for k in base.columns if k.startswith(('br','author','otherimprint')) and k not in keep)
        keep=[k for k in keep if k not in ('brief_mean','paren')]
        base=base.select(keep+(['count'] if t else []))
        features=extra(book,releases(r,t),t,D.cut)
        z=base.join(features,on=A,how='left').sort(A)
        if t==0:test=z
        else:frames.append(z.select(test.columns+['count']))
    return pl.concat(frames),test


def predict(D,path,steps):
    from tfm import filter_features,kumo
    train,test=prepare(D,path,steps)
    log('catalog launches',train.shape,test.shape)
    def v(k):return train[k].fill_null(0).to_numpy().astype('float64')
    # Give a larger share of the context to high-demand author catalogs.
    demand=(v('wtmax730')+1)**.42*(v('init91top3')+2)**.3*(v('genrebest')+6)**.28
    scale=np.where(v('brandlen')>0,1.8+.28*demand,3.)
    w=scale**.48*(v('price').clip(6,60)/16)**.35
    sel=np.random.default_rng(SEED+22).choice(len(train),size=36000,p=w/w.sum(),replace=False)
    x=train[sel].select(test.columns).to_pandas()
    y=np.log(v('count')[sel])
    cols=filter_features(x,y,100,True)
    pred=kumo(x[cols],y,test.select(list(cols)),reg=True,n=4)
    return test[A].to_numpy(),np.exp(pred.clip(0,8))
