"""Smooth exposure rates, ad targeting breadth and campaign context."""
from common import *
A='AdID';C=pl.col; K='IsClick';G='CategoryID';L='LocationID';H='HistCTR';U='UserID'

def build(D,h,T):
    # Campaign proxies for similar creatives
    title=C('Title').str.to_lowercase().str.replace_all('[^а-яa-z0-9 ]','').str.strip_chars()
    z=D.scan('AdsInfo').filter(C('IsContext')==1).select([A,L,G,'Price',title.str.extract(r'^(\S+)',1).alias('product'),title.str.extract(r'^(\S+ \S+)',1).alias('line'),
                  title.str.replace_all('[0-9]','').str.strip_chars().alias('letters'),title.str.extract(r'(\S+)$',1).alias('end'),C('Title').str.count_matches('[0-9]').alias('ndigs'),
                  C('Title').str.count_matches('[a-zA-Z]').alias('nlat'),C('Title').str.count_matches('[-/]').alias('separator')]).collect()
    v=h.select(A,U,L,G,'qid',K,H,'t','hour','day','p1','hasq','qlen','weekend').sort(A,'t',U)
    t=T-C('t');k=C(K);u=C(U)
    prev=C('t')-C('t').shift()
    lag=[prev.mean().alias('gapM'),prev.median().alias('gapmed'),prev.std().alias('gapstd'),prev.max().alias('gapmax'),prev.last().alias('gaplast'),(prev<1./24).mean().alias('within'),(prev<.01).mean().alias('within15')]
    # estimates of impression rate assuming a constant Poisson parameter
    # with a small Gamma prior, compared to more local estimates near cutoff
    ext=[]
    for days in [.5,1.5,2.5,4.,7.,40.]:
        w=(-t/days).exp()
        size=w.sum()/(days*(1.-np.exp(-T/days)))
        ext.extend([size.alias('expose'+str(days)),(w.sum()/(pl.len()+.1)).alias('frac'+str(days)),(C(H)*w).sum().truediv(w.sum()).alias('expect'+str(days))])
    e=v.group_by(A).agg([*lag,*ext,pl.len().alias('seen'),u.n_unique().alias('people'),C('day').n_unique().alias('ndays'),k.sum().alias('k'), C(H).mean().alias('ctr'),
        C(H).std().alias('variability'),(t.min()).alias('age'),t.max().alias('life'),(C('t').max()-C('t').min()).alias('range'),
        (C(H)==.04).mean().alias('maxed'),(C(H)==0).mean().alias('untrained'),C('hasq').sum().alias('query'),C('qlen').max().alias('longest'),C('qid').filter(C('hasq')>0).n_unique().alias('diffq'),
        k.filter(t<4).sum().alias('k4'),(t<4).sum().alias('last4'),(t<8).sum().alias('last8'),(t<2).sum().alias('last2'),(t<.5).sum().alias('last12h'),(t<.25).sum().alias('last6h'),
        t.filter(C('p1')>0).min().alias('pos1'),C(H).filter(C('hasq')>0).mean().alias('queryctr'),C(H).filter(C('hasq')==0).mean().alias('nonquery'),
        C('hour').first().alias('startHr'),C('hour').last().alias('endHr'),C('day').max().alias('lastday'),t.sort().get(1,null_on_oob=True).alias('second'),
        ((C('hour')<8)|(C('hour')>=21)).mean().alias('lowtime'),C('weekend').sum().alias('wk'),
        *[t.sort().get(r,null_on_oob=True).alias('nago'+str(r)) for r in [2,3,7,9,14,24,49]]])
    d=v.group_by(A,'day').agg(pl.len().alias('n'),C('t').min().alias('start'),C('t').max().alias('finish'),C('p1').sum().alias('top'),k.sum().alias('clicks'),C(H).mean().alias('c')).sort(A,'day')
    dd=d.group_by(A).agg(C('n').first().alias('nstart'),(C('n')==1).mean().alias('unique'),(C('n')>3).mean().alias('substantial'),
            (C('day')+1-C('finish')).median().alias('endtime'),C('n').reverse().get(1,null_on_oob=True).alias('prior'),
            (C('top')>0).mean().alias('effort'), C('n').filter(C('day')>=T-4).mean().alias('recent_density'),
            C('n').filter(C('day')>=T-4).max().alias('current_max'),C('c').std().alias('volatility'))
    z=z.join(e,on=A,how='left').join(dd,on=A,how='left')
    z=z.with_columns(pl.len().over(L).alias('locfreq'),(C('Price')/(C('Price').median().over(G)+1)).alias('relprice'),
          ((C('seen')+.5)/(C('range')+.6)).alias('flow'),((C('people')+.2)/(C('life')+.6)).alias('human'),(C('seen')/T).alias('rate_total'),
          ((C('age')+.05)/(C('gapmed')+.05)).alias('overdue'),((C('age')+.05)/(C('gapM')+.05)).alias('overdue2'),
          ((C('k4')+.45)/(C('last4')+12)).alias('current_ctr'),(C('last4')/(C('last8')+.5)).alias('present'),
          ((C('last2')+.5)/(C('last8')+1)).alias('recovery'),(C('ndays')/(C('life')+1)).alias('active'),(C('age')/(C('range')+.6)).alias('dropout'),
          (C('ctr')*C('seen')).alias('expected'),(C('variability')/(C('ctr')+.004)).alias('div'))
    campaign=[]
    for key in ['product','line','letters','end',G]:
        others=((C('seen').fill_null(0).sum().over(key)-C('seen').fill_null(0)))
        campaign.extend([pl.len().over(key).alias('freq'+key),others.alias('imps'+key),
              (C('seen').count().over(key)).alias('known'+key), C('ctr').mean().over(key).alias('avgctr'+key),C('flow').median().over(key).alias('typical'+key),
              C('last4').sum().over(key).alias('sum4'+key),C('last4').median().over(key).alias('med4'+key),C('active').mean().over(key).alias('active'+key),
              (C('flow')/(C('flow').median().over(key)+1)).alias('relative'+key),C('life').max().over(key).alias('old'+key),
              (C('k').sum().over(key)/(C('seen').sum().over(key)+20)).alias('actual'+key)])
    z=z.with_columns(campaign)
    z=z.with_columns((.38*C('expose1.5')+.28*C('expose4.0')+.18*C('expose40.0')+.16*C('flow')).alias('imps'),((C('k')+C('expected')*.45+.25)/(C('seen')*1.45+28)).alias('smoothed_ctr'))
    z=z.with_columns(((1.+C('smoothed_ctr')*C('imps')*3.1)/(C('imps')*4.05+3.)).alias('base'))
    return z.drop(G,'Price','product','line','letters','end').sort(A).cast({col:pl.Float32 for col in z.columns if col not in [A,G,'Price','product','line','letters','end']}).to_pandas().set_index(A).add_prefix('extra')
