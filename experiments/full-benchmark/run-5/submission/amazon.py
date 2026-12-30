"""Books: hierarchical demand forecasts and reader lifetime value.

Calendar-time histories, recurrence, reviewer style, genre, related works,
author release patterns, audience composition and demand momentum.
"""
from common import *
import gc
D=Data('amazon'); C=pl.col
U='customer_id'; A='product_id'; B='author'; G='genre'; P='price'; T='day'; R='rating'; V='verified'
PATH=Path('/work/amazon_val' if VAL else '/work/amazon_fit');PATH.mkdir(exist_ok=True)

def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def agg(df,key,prefix,exprs):
    z=df.group_by(key).agg(exprs)
    return z.rename({c:prefix+c for c in z.columns if c!=key})

def preptext():
    # Batch over the multi-GB text column; discard raw strings immediately.
    import pyarrow.parquet as pq
    batches=[]
    for i,batch in enumerate(pq.ParquetFile(D.file('review')).iter_batches(batch_size=125000)):
        h=pl.from_arrow(batch).filter(C('review_time')<=D.cut)
        text=C('review_text').fill_null('');sm=C('summary').fill_null('')
        h=h.select(U,A,R,C(V).cast(pl.Int8), (D.cut-C('review_time')).dt.total_days().cast(pl.Int16).alias(T),
              text.str.len_bytes().alias('length'),sm.str.len_bytes().alias('slen'),sm.str.contains(r'(?i)^(one|two|three|four|five) stars$').cast(pl.Int8).alias('stars'),
              text.str.count_matches('!').clip(0,30).cast(pl.Int8).alias('excl'),text.str.count_matches(r'\n').clip(0,50).cast(pl.Int8).alias('nl'),
              text.hash(seed=0).alias('textid'),
              *[text.str.contains('(?i)'+pattern).cast(pl.Int8).alias(name) for name,pattern in [
                    ('arc',r'honest review|free copy|for review|advanced? (reader|copy)|netgalley|in exchange|received.+?copy|complimentary|\barc\b'),
                    ('series',r'series|next (book|one)|sequel|trilogy'),('gift',r'gift|christmas|present|my (son|daughter|grand)'),('kindle',r'kindle|e-?book'),
                    ('purchase',r'purchase|bought|ordered|arrived|shipp|condition')]])
        batches.append(h)
        if i%20==0:log('text batch',i)
    h=pl.concat(batches,rechunk=True).drop_nulls([A,U]).with_columns((C('length')+1).log().cast(pl.Float32).alias('loglen'),(C('length')<35).cast(pl.Int8).alias('brief'),(C(R)==5).cast(pl.Int8).alias('five'))
    h.sort(T,A,U,descending=[True,False,False]).write_parquet(PATH/'reviews.parquet',compression='lz4')
    log('processed',h.shape)

def load():
    global people,articles,reviews
    u=C('customer_name').fill_null('')
    people=D.scan('customer').sort(U).select([U,u.str.len_chars().alias('ulen'),pl.len().over('customer_name').alias('unamefreq'),
        (u=='Amazon Customer').cast(pl.Int8).alias('amazon'),(u=='Kindle Customer').cast(pl.Int8).alias('kindlename'),u.str.count_matches(' ').alias('spaces'),
        u.str.contains('[0-9]').cast(pl.Int8).alias('digit'),(u==u.str.to_uppercase()).cast(pl.Int8).alias('caps'),
        u.str.contains('(?i)book|review|read|kindle|author|writer|blog|novel|page').cast(pl.Int8).alias('bookname'),
        u.str.contains(r'(?i)phd|dr\.|ph\.d|prof|teacher|library').cast(pl.Int8).alias('prof')]).collect()
    title=C('title'); desc=C('description').fill_null('')
    clean=lambda c:c.str.replace_all('&amp;','&').str.to_lowercase().str.strip_chars()
    genre=C('category').list.get(1,null_on_oob=True).fill_null('')
    a=D.scan('product').with_columns(clean(genre).alias(G),clean(C('brand')).str.replace("^visit amazon's ",'').str.replace(' page$','').alias(B),
        clean(C('category').list.get(2,null_on_oob=True).fill_null('')).alias('sub'),clean(title).str.split(':').list.first().str.split('(').list.first().str.strip_chars().alias('shorttitle'))
    a=a.select([A,C(P).cast(pl.Float32),B,G,'sub','shorttitle',
        title.str.len_chars().alias('titlelen'),desc.str.len_bytes().alias('desclen'),C('brand').str.len_chars().alias('brandlen'),C('category').list.len().alias('ngenres'),
        C('brand').str.starts_with('Visit Amazon').cast(pl.Int8).alias('authpage'),genre.str.contains('amp;').cast(pl.Int8).alias('encoded'),
        title.str.count_matches(' ').alias('twords'),title.str.contains('amp;|&quot;').cast(pl.Int8).alias('entities'),
        title.str.contains('[0-9]').cast(pl.Int8).alias('tnum'),title.str.contains(r'\(').cast(pl.Int8).alias('paren'),
        title.str.extract(r'\b(20[01][0-9])\b',1).cast(pl.Float32).alias('pubyear'),
        *[title.str.contains('(?i)'+s).cast(pl.Int8).alias('t'+str(i)) for i,s in enumerate(['edition','novel','series','(book|volume|vol) [0-9]','christmas|holiday|advent|santa','illustrated','guide','workbook|study|textbook','box(ed)? set','diet|weight loss|health','coloring','cookbook','calendar','children|kids','bible','romance|love'])],
        *[desc.str.contains('(?i)'+s).cast(pl.Int8).alias('d'+str(i)) for i,s in enumerate(['bestsell|best sell','new york times','series|trilogy','award|prize',r'20(14|15|16)','amazon','kindle','edition','author'])],
        *[pl.len().over(k).alias(k+'freq') for k in [B,G,'sub','shorttitle',P]],
        *[C(G).str.contains(s).cast(pl.Int8).alias('topic'+str(i)) for i,s in enumerate(['literature','mystery','romance','fiction','teen','history','biograph','children','christian','science','business','health','craft','religion'])]
    ]).collect().sort(A)
    articles=a.with_columns([C(k).rank('dense').cast(pl.Int32) for k in [B,G,'sub','shorttitle']])
    reviews=pl.read_parquet(PATH/'reviews.parquet')
    log('loaded',reviews.shape)

# Days since first/last event, number of occasions, and smoothed count rates.
def activity():
    a=C('ago')
    expr=[pl.len().alias('n'),a.min().alias('last'),a.max().alias('first'),(a.max()-a.min()).alias('span'),a.mean().alias('avgdate'),a.std().alias('stddate'),
        a.n_unique().alias('days'), (a//7).n_unique().alias('weeks'),(a//30).n_unique().alias('months'),(a//91).n_unique().alias('quarters'),(a//365).n_unique().alias('years'),
        a.filter(a>=91).min().alias('before'),a.filter(a<91).max().alias('start91'),(a<1).sum().alias('today'),
        ((a>=365-91)&(a<365)).sum().alias('season'),((a>=730-91)&(a<730)).sum().alias('season2'),
        *[(-a/k).exp().sum().alias('e'+str(k)) for k in [5,20,60,120,400]],
        (1/(a+2)).sum().alias('power')]
    for k in [3,7,14,30,45,60,91,120,182,273,365,730]:
        expr.append((a<k).sum().alias('n'+str(k)))
        if k in [30,91,182,365]:expr.append(a.filter(a<k).n_unique().alias('days'+str(k)))
    return expr

def ratios(z):
    return z.with_columns([(C('n'+str(a))/(C('n'+str(b))+1)).alias('frac'+str(a)+'_'+str(b)) for a,b in [(7,30),(14,91),(30,91),(91,182),(91,365),(182,365),(91,''),(365,'')]]+
        [(C('n')/(C('first')+45)).alias('freq'),(C('days')/(C('first')+45)).alias('freqd'),(C('n91')/(C('first')+2).clip(1,93)).alias('freq91'),
        (C('days91')/(C('first')+2).clip(1,93)).alias('freqd91'), (C('days')/C('n')).alias('distinct'), (C('days91')/(C('n91')+.01)).alias('distinct91'),
        ((C('last')+2)/(C('first')+5)).alias('absence'),(C('span')/C('days')).alias('gapsize'),((C('n')-C('n91'))/(C('first')-91).clip(30,None)).alias('freqprior'),
        (C('days')/C('quarters')).alias('dq'),(C('quarters')/(C('first')+91)).alias('qfreq'),(C('weeks')/C('months')).alias('wm'),
        (C('n91').cast(pl.Int32)*2-C('n182').cast(pl.Int32)).alias('growth'),(C('n365')-C('n91')).alias('trailing'),
        (C('e20')/(C('e120')+.1)).alias('momentum'),(C('e5')/(C('e60')+.1)).alias('jump')])

def coverage():
    return stats('rating verified five length loglen slen stars excl nl arc series gift kindle purchase brief','mean')+stats('rating loglen','std')

def audience(a,h):
    # propagate reader behavior to the books they reviewed
    w=h.join(a.select(U,'n','days','first','n91','n365','verified_mean','loglen_mean','price_mean','bookname','kindlename'),on=U,how='left')
    w=w.with_columns(C('n').log().alias('hist'),(C('first')==C('ago')).alias('firstby'),(C('days')==1).alias('single'),
        (C('n')<5).alias('small'),(C('n')>=40).alias('prolific'),(C('days')/(C('first')+45)).alias('rfreq'))
    terms=stats('rating verified loglen stars excl arc series gift kindle purchase brief hist n91 n365 first single small firstby prolific rfreq verified_mean loglen_mean price_mean bookname kindlename','mean')
    terms+=stats('rating loglen hist','std')+stats('n','max')
    return agg(w,A,'w',terms)

def itemfeat(t,h,week,a):
    # Demand history independent of whether the item has any prior-quarter reviews.
    ex=activity()+coverage()+stats('customer_id textid','n_unique')+stats('customer_id','mean std max')
    for k in [14,30,91,182]:
        m=C('ago')<k
        for c in [R,V,'loglen','arc']:
            ex.append(C(c).filter(m).mean().alias(c+str(k)))
    ex.extend([C('ago').filter(C(V)==1).min().alias('lastverified'),C('ago').filter(C(V)==1).max().alias('firstverified'),(C(V)==1).sum().alias('vercount')])
    z=ratios(agg(h,A,'',ex))
    z=z.join(audience(a,week),on=A,how='left')
    # Time-series of weekly review volumes
    by=h.filter(C('ago')<365).group_by(A,(C('ago')//7).alias('wk')).agg(pl.len().alias('size'))
    z=z.join(agg(by,A,'weekly',stats('size','max mean std')+[C('size').filter(C('wk')<13).max().alias('peak'),C('wk').filter(C('size')==C('size').max()).min().alias('peakage')]),on=A,how='left')
    z=z.with_columns((C('n')-C('customer_id_n_unique')).alias('duplicates'),(C('textid_n_unique')/C('n')).alias('variety'),(C('verified91')-C('verified_mean')).alias('vshift'),
        (C('rating91')-C('rating_mean')).alias('change'),(C('n91')/(C('weeklypeak')+1)).alias('spike'),(C('n91')/(C('weeklysize_max')+1)).alias('versuspeak'))
    z=articles.join(z,on=A,how='left')
    # Related works and authors: how many other works were released recently,
    # how successful were they? Handles cold starts without a prior event.
    f=lambda c:C(c).cast(pl.Float64).fill_null(0)
    z=z.with_columns((f('n')>0).alias('known'),(C('first')<365).fill_null(False).alias('newyr'),(C('first')<91).fill_null(False).alias('newq'))
    author=agg(z,B,'br',stats('known newyr newq n n91 n365 n30 vercount','sum')+stats('n n91 n365 n30 first','max')+stats('first last','min')+stats('n n91 price rating_mean first verified_mean loglen_mean','mean')+stats('n n91','median')+[C('n91').filter(C('newq')).mean().alias('newmean'),C('n365').filter(C('newyr')).mean().alias('newyearmean')])
    z=z.join(author,on=B).with_columns([
        (f('br'+c+'_sum')-f(c)).alias('others'+c) for c in ['n','n91','n365','n30']]+[
        (C(P)/(C('brprice_mean')+1)).alias('relprice'),(C('brn91_sum')/(C('brn365_sum')+1)).alias('authortrend'),(C('brn365_sum')/(C('brn_sum')+1)).alias('authorrecent'),
        (C('brn365_sum')/(C('brknown_sum')+1)).alias('authorrate'),(C('brn91_sum')/(C('brknown_sum')+1)).alias('authornow'),
        (C('n91')/(C('brn91_sum')+1)).alias('share'),(C('first')-C('brfirst_min')).alias('latesttitle'),
        (C('brknown_sum')/C('authorfreq')).alias('available'),(C('brnewyr_sum')/(1+C('brknown_sum'))).alias('newratio')])
    # Catalog neighborhoods (imprint / subject / other editions)
    z=z.with_columns((C(A)//50).alias('imprint'))
    z=z.with_columns([f(c).mean().over(k).alias('other'+k+c) for k in ['shorttitle','imprint','sub'] for c in ['n','n91','n365','known','newyr']])
    return z.drop('imprint',B,G,'sub','shorttitle')

def userfeat(t,h,week):
    ix=week.select(U).unique()
    q=h.join(ix,on=U,how='semi').join(articles.select(A,P,G,B,'sub'),on=A).sort(T,A,descending=[True,False])
    ex=activity()+coverage()+stats('price','mean max min median std sum')+stats('genre author sub product_id textid','n_unique')+stats('product_id','min mean max')+stats('price rating verified length loglen slen stars excl nl arc series gift kindle purchase brief','last')
    for k in [30,91,182,365]:
        m=C('ago')<k
        ex.append(C(P).filter(m).sum().alias('value'+str(k)))
        if k==91:
            ex+= [C(c).filter(m).mean().alias(c+'91') for c in [R,V,P,'loglen','slen','stars','brief','gift','arc','series','kindle','purchase','excl']]
            ex+= [C(c).filter(m).n_unique().alias(c+'91') for c in [A,G,B,'sub']]
            ex+= [C(P).filter(m).max().alias('maxp91'),C(P).filter(m).median().alias('medp91')]
    ex.extend([C('ago').filter(C(V)==1).min().alias('lastverified'),C('ago').filter(C(V)==0).min().alias('lastunver'),
        C('ago').filter(C('arc')==1).min().alias('lastarc'),C('ago').filter(C('stars')==1).min().alias('laststars'),
        C('ago').filter(C('brief')==1).min().alias('lastbrief')])
    z=ratios(agg(q,U,'',ex)).join(people,on=U)
    # Gap distribution and reviews per occasion. Several reviews the same day
    # often reflect one order or a single burst of writing, not habitual use.
    d=q.group_by(U,'ago').agg([pl.len().alias('count'),C(P).sum().alias('paid'),C('loglen').mean().alias('dl'),C(V).mean().alias('dv')]).sort(U,'ago',descending=[False,True])
    d=d.with_columns((C('ago').shift(1).over(U)-C('ago')).alias('gap'))
    e=stats('count gap paid','max last mean std median')+stats('gap','min')+stats('dl dv','last')
    e.extend([(C('gap')<=k).sum().alias('short'+str(k)) for k in [1,7,30,91,180]])
    e.extend([C('gap').filter(C('ago')<91).mean().alias('gap91'),C('ago').filter(C('gap')>=91).min().alias('renew'),(C('count')>1).mean().alias('multiple'),C('count').filter(C('ago')<91).max().alias('peak91')])
    z=z.join(agg(d,U,'d',e),on=U)
    z=z.with_columns((C('last')/(C('dgap_mean')+5)).alias('pastdue'),(C('dgap_last')/(C('dgap_mean')+5)).alias('change'),
                  (C('value91')/(C('price_sum')+1)).alias('recentval'),(C('price_sum')/(C('first')+45)).alias('valuefreq'),(C('price91')/(C('price_mean')+1)).alias('pricechange'),
                  (C('n')-C('product_id_n_unique')).alias('ndup'),(C('textid_n_unique')/C('n')).alias('vocab'),(C('genre_n_unique')/C('n')).alias('diversity'),(C('author_n_unique')/C('n')).alias('variety'),
                  (C('rating91')-C('rating_mean')).alias('rshift'),(C('verified91')-C('verified_mean')).alias('vshift'),(C('loglen91')-C('loglen_mean')).alias('lshift'),
                  (C('dshort91')/C('days')).alias('repeat'),(C('n91')/(C('dpeak91')+.1)).alias('regular'),(C('n91')/(C('dcount_last')+.1)).alias('burst'),
                  (C('dgap_std')/(C('dgap_mean')+1)).alias('uncertainty'),(C('price_std')/(C('price_mean')+1)).alias('spread'))
    return z

def bookmix(u,books,w):
    book=books.select(A,'n','n91','days','first','rating_mean','verified_mean','wprolific_mean','wfirstby_mean','wbookname_mean','wrfreq_mean','brn365_sum','authorfreq','price','genrefreq','authpage','titlelen','desclen',*[c for c in books.columns if c.startswith('topic')])
    d=w.select(U,A,'ago').join(book,on=A).with_columns((C('first')-C('ago')).alias('atage'),(C('first')==C('ago')).alias('early'),(C('first')<91).alias('newrelease'),C('n').log().alias('logn'),(C('n91')/C('n')).alias('recent'),(C('n91')/(C('first')+5).clip(1,96)).alias('speed'))
    terms=stats('n n91 first recent logn speed early newrelease atage rating_mean verified_mean wprolific_mean wfirstby_mean wbookname_mean wrfreq_mean brn365_sum authorfreq genrefreq authpage titlelen desclen','mean')
    terms+=stats('first n n91 logn','min max std')+stats(' '.join([c for c in books.columns if c.startswith('topic')]),'mean')
    return u.join(agg(d,U,'books',terms),on=U)

STEPS=[0]+[91*i for i in range(1,12)]+[91*i+45 for i in range(1,5)]

def snapshot(t):
    h=reviews.filter(C(T)>=t).with_columns((C(T)-t).alias('ago'))
    week=h.filter(C('ago')<91)
    u=userfeat(t,h,week)
    log('readers',t,u.shape)
    a=itemfeat(t,h,week,u)
    u=bookmix(u,a,week)
    if t:
        nxt=reviews.filter((C(T)>=t-91)&(C(T)<t))
        y=nxt.join(articles.select(A,P),on=A).group_by(U).agg(C(P).sum().alias('ltv'),pl.len().alias('count'))
        u=u.join(y,on=U,how='left').with_columns(C('ltv','count').fill_null(0))
        a=a.join(nxt.group_by(A).len(name='count'),on=A,how='left').with_columns(C('count').fill_null(0))
        # No sample of the historical item objectives needs a row inactive
        # both in the prior quarter and in the label interval.
        a=a.filter((C('count')>0)|(C('n91')>0))
    for key,z in [(U,u),(A,a)]:
        z.sort(key).cast({k:pl.Float32 for k in z.columns if k!=key}).write_parquet(PATH/f'{key}_{t}.parquet',compression='lz4')
    log('snapshot',t,u.shape,a.shape)

if __name__=='__main__':
    if '--cached' not in sys.argv:
        if '--textcached' not in sys.argv:preptext()
        load()
        from amplus import extract
        for t in STEPS:
            snapshot(t)
            extract(D,PATH,t,reviews,articles,people)
        del articles,reviews,people
        gc.collect()
    if '--features' not in sys.argv:
        from amazonfit import train
        train(D,PATH,STEPS)
