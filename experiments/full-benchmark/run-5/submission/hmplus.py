"""Basket and buyer-context effects for customer continuation."""
from common import *
C=pl.col
U='customer_id'; A='article_id'; P='price'; T='day'; B='product_code'; G='product_type_no'; S='section_no'; L='colour_group_code'; DE='department_no'

def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def prepare(daily,items,purchases,customers,items_meta):
    # Static customer registry covariates
    cust=customers.select(U,'age','pops','Active')
    d=daily.with_columns([(C(T)-C(T).shift(-1).over(U)).alias('nextgap'),
                  C('freq').log().alias('popularity'), (C('cum')+1).log().alias('ucount'),
                  (C('gap')<8).fill_null(False).cast(pl.Int8).alias('repeat'),
                  (C('freq')<2).alias('first'),(C('freq')>10).alias('experienced')]).join(cust,on=U)
    d=d.with_columns((C('nextgap')<8).fill_null(False).cast(pl.Int8).alias('returns'))
    tx=purchases.select(A,U,T,P,'online','offer').join(items.select(A,T,'full','launched','itotal','n','on','off'),on=[A,T])
    tx=tx.with_columns([(C('launched')-C(T)).alias('la'), (C('launched')-C(T)<4).alias('launch'),
                        C('itotal').log().alias('itx'),(C(P)/C('full')).alias('pct'),(C('on')/C('n')).cast(pl.Float32).alias('itemweb'),
                        (C(P)%100).alias('cents'),(C(P)<.9*C('full')).cast(pl.Int8).alias('low')])
    # Customer-specific familiarity with each style
    tx=tx.join(d.select(U,T,'freq','size','returns','popularity','ucount','repeat','first','experienced','age','Active','pops'),on=[U,T]).join(items_meta.select(A,B,G,S,DE,L),on=A)
    return tx,d

def features(t,tx,d):
    w=tx.filter((C(T)>=t)&(C(T)<t+7))
    ids=w.select(U).unique()
    h=tx.filter((C(T)>=t)&(C(T)<t+35))
    m=C(T)>=t+7
    # audience of each item, including only repeat labels already known
    aq=h.group_by(A).agg([*stats('age pops popularity ucount repeat first experienced Active size','mean'),*stats('age','std'),
                 (C('returns').filter(m).sum()+2).truediv(m.sum()+10).alias('buyafter'),pl.len().alias('copies')])
    q=w.join(aq,on=A)
    e=stats('age_mean age_std popularity_mean ucount_mean first_mean repeat_mean experienced_mean size_mean Active_mean buyafter pops_mean copies la launch pct itemweb low','mean')
    e+=stats('popularity_mean experienced_mean buyafter copies itemweb la pct','max min')
    e+= [C('popularity_mean').std().alias('diverse'),(C('age_mean')-C('age')).abs().mean().alias('agediff'),
        (C('la')>150).mean().alias('classic'),(C('itotal')<=10).sum().alias('rarities'),
        (C('cents')==49).sum().alias('half'),(C('cents')==99).sum().alias('regular'),(C('cents')==0).sum().alias('evenprice'),
        ((C('pct')-.9).abs()<.01).sum().alias('off10'),((C('pct')-.8).abs()<.01).sum().alias('off20'),
        (C('pct')<.6).sum().alias('off40'),(C(P)%100).n_unique().alias('ncent'),
        C(S).mode().min().alias('section'),C(G).mode().min().alias('type'),C(DE).mode().min().alias('department'),C(L).mode().min().alias('color'),
        *[C(c).filter(C('online')==v).mean().alias(c+'x'+str(v)) for c in [P,'pct','offer','launch','itemweb','age_mean','popularity_mean'] for v in [0,1]]]
    current=q.group_by(U).agg(e)
    # historical buyer interests
    hu=tx.filter(C(T)>=t+7).join(ids,on=U,how='semi')
    hist=hu.group_by(U).agg(stats('article_id product_code product_type_no department_no section_no colour_group_code','n_unique')+
        stats('pct offer itx launch la itemweb low price online','mean')+stats('price','std max')+[pl.len().alias('total')])
    z=current.join(hist,on=U,how='left',suffix='_hist')
    for key in [A,B,DE,G]:
        cnt=hu.group_by(U,key).agg(pl.len().alias('nkey'),(C(T).min()-t).alias('since'))
        sim=w.join(cnt,on=[U,key],how='left').group_by(U).agg(C('nkey').max().alias(key+'_favorite'),C('since').min().alias(key+'_last'),
           (C('nkey').is_not_null()).mean().alias(key+'_fraction'),(C('nkey').fill_null(0).mean()).alias(key+'_prior'))
        z=z.join(sim,on=U,how='left')
    # Longer and channel-specific exponential histories
    dh=d.filter(C(T)>=t).join(ids,on=U,how='semi').with_columns((C(T)-t).alias('lag'))
    lag=C('lag')
    e=[]
    for k in (3.,15.,45.,130.,300.):
        for c in ['anyshop','anyweb','spent','dupes']:
            e.append((C(c)*(-lag/k).exp()).sum().alias(c+'wt'+str(k)))
    for k in (0,1,2,3,4,5,6):
        e.extend([(lag==k).sum().alias('d'+str(k)),(lag%7==k).sum().alias('day'+str(k))])
    e.extend([C('gap').filter(lag<35).min().alias('minrecent'),C('gap').filter(lag<7).max().alias('lastmonth'),
        lag.filter(lag>=7).std().alias('lagstd'),(C('gap')<4).filter(lag>=7).sum().alias('before4'),
        (C('dupes')>0).mean().alias('anydupe'),(C('spent')==C('spent').max()).filter(lag==lag.min()).first().alias('maxbasket'),
        *[C('lag').filter(C(k)>0).max().alias('first'+k) for k in ['online','store']],
        *[C(k).sort_by('lag').get(1,null_on_oob=True).alias('second'+k) for k in ['lag','online','store','spent','size']]])
    z=z.join(dh.group_by(U).agg(e),on=U)
    return z.sort(U).cast({k:pl.Float32 for k in z.columns if k!=U})
