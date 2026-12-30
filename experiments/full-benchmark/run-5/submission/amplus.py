"""Additional context about author demand, reader cohorts, and launch curves."""
from common import *
C=pl.col; U='customer_id'; A='product_id'; B='author'; G='genre'; P='price'; T='day'; R='rating'; V='verified'

def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def agg(df,key,prefix,exprs):
    z=df.group_by(key).agg(exprs)
    return z.rename({c:prefix+c for c in z.columns if c!=key})

def timing(key,m):
    a=C('ago')
    # Distribution over distinct occasions as well as over reviews
    d=m.group_by(key,'ago').agg([pl.len().alias('daily'),C('verified').mean().alias('ver'),C('loglen').mean().alias('len')]).sort(key,'ago')
    d=d.with_columns((a.shift(-1).over(key)-a).alias('inter'),(a.max().over(key)-a).alias('since'),(a%7).alias('weekday'))
    ex=[a.get(1,null_on_oob=True).alias('second'),a.get(2,null_on_oob=True).alias('third'),C('daily').first().alias('lastcnt'),
        C('daily').get(1,null_on_oob=True).alias('secondcnt'),(a%7).n_unique().alias('wdcount'),C('daily').last().alias('launch'),
        C('inter').filter(a<91).median().alias('median'),C('inter').filter(a<91).mean().alias('mean'),
        *stats('inter','median max std first'),(C('daily')*(-a/7).exp()).sum().alias('int7'),(C('daily')*(-a/40).exp()).sum().alias('int40'),
        (C('daily')*(-a/240).exp()).sum().alias('int240'),(-a/30).exp().sum().alias('dt30'),(-a/180).exp().sum().alias('dt180')]
    for k in [3,14,30,91]:
        ex.extend([C('daily').filter(C('since')<k).sum().alias('start'+str(k)),
                   C('daily').filter(a<k).max().alias('max'+str(k))])
    if key==A:
        for k in [7,14,30,60,91]:
            ex.extend([C('daily').filter(a.is_between(k,2*k-1)).sum().alias('prev'+str(k)),
              (C('daily')*C('ver')).filter(a<k).sum().alias('verified'+str(k))])
        ex.extend([(C('daily')*C('ver')).filter(C('since')<14).sum().alias('launchver'),C('ver').first().alias('lastver'),C('len').first().alias('lastlen')])
    else:
        ex.extend([((C('inter')%7)==0).mean().alias('weekly'),(a.filter(a>=182).min()).alias('prev182'),(C('inter')>91).sum().alias('dormancy'),
                   (a<7).sum().alias('days7'),(a<14).sum().alias('days14'),(C('inter')<=3).mean().alias('bursts')])
    return agg(d,key,'g',ex)

def extract(D,path,t,reviews,articles,people):
    h=reviews.filter(C(T)>=t).with_columns((C(T)-t).alias('ago'))
    w=h.filter(C('ago')<91)
    current=w.select(U).unique()
    u=h.join(current,on=U,how='semi').select(U,A,'ago','verified','loglen')
    # Reader cohorts: nearby catalogue and account identifiers can share
    # audience preferences and history. All counts computed from past logs.
    readers=h.group_by(U).agg(pl.len().alias('read'),C('ago').min().alias('last'),C('ago').max().alias('first'),
        C(A).min().alias('minbook'),C(A).max().alias('maxbook'),C(R).mean().alias('rt'),C('loglen').mean().alias('revlen'),C('verified').mean().alias('ver'))
    readers=readers.with_columns((C('last')<91).alias('active'),C('read').log().alias('lread'),(C('read')>=6).alias('experienced'))
    extra=current.join(readers,on=U)
    for k in [20,200]:
        bucket=agg(readers.with_columns((C(U)//k).alias('cohort')),'cohort','co'+str(k),[pl.len().alias('known'),C('minbook').n_unique().alias('unique')]+stats('first last lread active experienced minbook maxbook revlen ver','mean')+stats('minbook','std'))
        extra=extra.with_columns((C(U)//k).alias('cohort')).join(bucket,on='cohort').drop('cohort')
        extra=extra.with_columns((C('minbook')-C('co'+str(k)+'minbook_mean')).alias('taste'+str(k)))
    # Position relative to a book's audience in *historical* reviews.
    itemrank=h.group_by(A).agg(pl.len().alias('reviews'),C(U).max().alias('umax'),C(U).mean().alias('uavg'),C(U).std().alias('usd'))
    u2=u.join(itemrank,on=A).with_columns([(C(U).cast(pl.Float32)-C('uavg')).truediv(C('usd')+10).alias('rel'),(C(U)==C('umax')).alias('ismax'),
                (C('umax')-C(U)).alias('dx'),C('reviews').log().alias('lreviews'),(C(U)/(C('umax')+1)).alias('prox')])
    u2=u2.with_columns(pl.len().over(A,C(U)//64).alias('samebook'))
    profile=agg(u2,U,'prof',stats('dx prox rel lreviews samebook','min mean max')+stats('ismax','sum mean'))
    extra=extra.join(profile,on=U).drop('maxbook','rt','revlen','ver','active','lread','experienced','read','first','last','minbook')
    timing_u=timing(U,u)
    extra=extra.join(timing_u,on=U)
    # Country-wide exposure fluctuates even within a 91d interval; benchmark
    # the title against the other books in its category.
    tq=timing(A,h)
    catalog=h.group_by(A).agg([(C('ago')<91).sum().alias('current'),(C('ago').is_between(91,181)).sum().alias('prev'),
        (C('ago').is_between(274,364)).sum().alias('ly'),(C('ago').is_between(365,455)).sum().alias('prevly'),
        C('ago').max().alias('vintage')])
    b=articles.select(A,B,G,'sub','shorttitle').join(catalog,on=A,how='left')
    b=b.with_columns([(C('vintage')<365).alias('debut'),(C('vintage')<91).alias('launch'),
                  (C('current')/(C('vintage')+1).clip(7,91)).alias('rate')])
    author=agg(b,B,'auth',stats('rate','max mean')+[C('current').filter(C('launch')).max().alias('peak'),C('current').filter(C('debut')).max().alias('yearpeak'),
        (C('current')>10).sum().alias('winners'),(C('current')>0).sum().alias('live'),(C('ly')>0).sum().alias('lly'),C('ly').sum().alias('priorseason')])
    b=b.join(author,on=B).join(tq,on=A,how='left')
    for grouping in ['sub',G]:
        b=b.with_columns(((C('ly').sum().over(grouping)+40.)/(C('prevly').sum().over(grouping)+40.)).alias('yoy'+grouping),
              ((C('current').sum().over(grouping)+40.)/(C('prev').sum().over(grouping)+40.)).alias('momentum'+grouping))
    b=b.with_columns(C('gstart91').max().over(B).alias('authorbest'),C('gstart91').mean().over(B).alias('authortypical'),
                     C('gstart91').filter(C('debut')).mean().over(B).alias('authornew'))
    b=b.drop(B,G,'sub','shorttitle','vintage','current','launch','debut')
    for key,z in [(U,extra),(A,b)]:
        z.sort(key).cast({k:pl.Float32 for k in z.columns if k!=key}).write_parquet(path/f'plus_{key}_{t}.parquet',compression='lz4')
    log('context',t,extra.shape,b.shape)
