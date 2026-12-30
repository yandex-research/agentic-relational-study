"""User-level features at daily cutoffs. sr, visits, phones are time ordered within user."""
import numpy as np
import polars as pl
import pandas as pd
from polars import col as C
from events import DAY

# parent families of ads; not all categories have contextual inventory
NO_ADS = [4,7,11]
CARS = [43,48,14,23,58]
FASHION = [22,60]
ELECTRONICS = [41,2,25,29,44,13,26,36,51]


def static_features(agents):
    return agents.select('u','agent','os','device','family',
        (C('device')==2014).alias('pc'),
        *[pl.len().over(k).alias('freq_'+k) for k in ('agent','os','device','family')],
        pl.len().over(['os','family']).alias('freq_osfam'),
        (C('os').is_in([7,20,43,9])).alias('commonos'),
        (C('family').is_in([25,64,62,85])).alias('commonfam'))


def agg(df, stats, prefix=''):
    return df.group_by('u').agg([v.alias(prefix+k) for k,v in stats.items()])


def cnt(k):
    return C(k).n_unique()


def sum_(k):
    return C(k).sum()


def mean(k):
    return C(k).mean()


def temporal(df, t):
    gap,sec,day = C('gap'),C('t'),C('d')
    hr = sec % DAY // 3600
    age = (t*DAY-sec)/DAY
    weekend = day.is_in([0,1,6,7,8,9,14,15,16])  # Russian holidays included
    return {
        '':pl.len(), 'days':cnt('d'), 'rec':age.min(), 'age':age.max(),
        'avgrec':age.mean(), 'span':age.max()-age.min(), 'sessions':(gap>1800).sum()+1,
        'hours':(sec//3600).n_unique(), 'ips':cnt('ip'),
        'wk':weekend.mean(), 'wkn':weekend.sum(), 'weekdays':(day%7).n_unique(),
        'night':(hr<7).mean(), 'eve':(hr>=18).mean(), 'wkdaytime':((~weekend)&hr.is_between(8,17)).mean(),
        'late':(hr>=22).mean(), 'lasthr':hr.last(), 'meanhour':hr.mean(),
        'duration':gap.filter(gap<=1800).sum()/60, 'fast':(gap<=10).mean(),
        'medgap':gap.median(), 'meangap':gap.filter(gap<=1800).mean(),
        'maxgap':gap.max(), 'longgap':(gap>6*3600).sum(), 'lastgap':gap.last(),
        '1d':(age<=1).sum(), '2d':(age<=2).sum(), '4d':(age<=4).sum(), '7d':(age<=7).sum(),
        '1h':(age<=1/24).sum(), 'exp':(0.7**age).sum(), '2hexp':(0.5**(12*age)).sum(),
    }


def composition():
    cat,par = C('cat'),C('parent')
    return {
        'cats':cnt('cat'), 'pars':cnt('parent'), 'locs':cnt('loc'), 'regions':cnt('region'),
        'chg':sum_('change'), 'chgp':mean('change'),
        'cars':cat.is_in(CARS).mean(), 'auto':(par==6).mean(),
        'property':(par==4).mean(), 'na':par.is_in(NO_ADS).mean(),
        'clothing':cat.is_in(FASHION).mean(), 'family':(par==3).mean(),
        'home':(par==9).mean(), 'furn':(cat==38).mean(), 'phone':(cat==41).mean(),
        'electronics':par.eq(12).mean(), 'parts':(cat==34).mean(),
        'price':mean('price'), 'price_max':C('price').max(), 'price_std':C('price').std(),
        'cap':C('cat').last(), 'parlast':C('parent').last(),
        'poploc':C('loc').is_in([334,497]).mean(),
    }


def user_search(s,t):
    age=(t*DAY-C('t'))/DAY
    click=C('y')>0
    a={**temporal(s,t),**composition(),
        'y':sum_('y'), 'ytop':sum_('ytop'), 'yf':sum_('newclick'), 'ycats':C('cat').filter(click).n_unique(),
        'yrec':age.filter(click).min(), 'yage':age.filter(click).max(), 'ydays':C('d').filter(click).n_unique(),
        'ywk':C('y').filter(C('d').is_in([0,1,6,7,8,9,14,15,16])).sum(),
        'ye':(C('y')*0.7**age).sum(), 'ymax':C('y').max(), 'yq':C('y').filter(C('qlen')>0).sum(),
        'imps':sum_('n3'), 'h':mean('h'), 'hs':sum_('hsum'), 'hmax':C('hmax').max(),
        'hmed':C('h').median(), 'hlast':C('h').last(), 'admatch':mean('match'),
        'fresh':sum_('fresh'), 'fresh2':sum_('fresh2'), 'freshh':sum_('freshh'),
        'title':mean('title'), 'orgtitle':mean('orgtitle'), 'orgprice':mean('orgprice'),
        'n1':sum_('n1'), 'n2':sum_('n2'), 'n2p':mean('n2'), 'n1p':mean('n1'),
        'full':(C('n')==5).sum(), 'fullp':(C('n')==5).mean(), 'norg':(C('n1')>0).sum(),
        'nres':mean('n'), 'nimps':mean('n3'), 'ad1s':cnt('ad1'), 'ad7s':cnt('ad7'),
        'ncat':(C('cnum')==1).sum(), 'nq':(C('qnum')==1).sum(),
        'queries':cnt('q'), 'queried':(C('qlen')>0).sum(), 'queryp':(C('qlen')>0).mean(),
        'qlen':mean('qlen'), 'digits':mean('digits'), 'qchg':sum_('qchange'),
        'login':mean('login'), 'lastlogin':C('login').last(), 'level':mean('cat_level'),
        'loclevel':mean('loc_level'), 'cat0':(C('cat')==0).mean(), 'cat12':(C('cat')==12).mean(),
        'e':sum_('eh'), 'em':mean('eh'), 'ew':(C('eh')*0.7**age).sum(),
        'fast2':(C('gap')<4).sum(), 'slow':C('gap').is_between(40,600).mean(),
    }
    for i in [1,2,4,7]:
        for dest,src in (('y','y'),('e','eh'),('f','fresh')):
            a[dest+str(i)+'d']=C(src).filter(age<=i).sum()
    for src in ('y','eh','h','fresh','change'):
        a['last10'+src]=C(src).tail(10).sum()
    return agg(s,a,'s')


def user_view(v,t):
    d,r=C('delay'),C('rdelay')
    age=(t*DAY-C('t'))/DAY
    a={**temporal(v,t),**composition(),
        'ads':cnt('ad'), 'rep':(C('anum')>1).mean(), 'maxrep':C('anum').max(),
        'title':mean('title_len'), 'ctxcats':(~C('parent').is_in(NO_ADS) & ~C('cat').is_in(CARS)).sum(),
        'inmin':(d<=60).sum(),'in10min':(d<=600).sum(), 'same':((d<=600)&(C('sp')==C('parent'))).sum(),
        'samecat':((d<=600)&(C('sc')==C('cat'))).sum(),
        'organic':(r<=600).sum(), 'organic1':((r<=600)&(C('typ')==1)).sum(),
        'organic2':((r<=600)&(C('typ')==2)).sum(), 'slothi':((r<=600)&(C('pos')==2)).sum(),
        'organic_short':(r<=60).sum(), 'organicall':r.is_not_null().sum(),
        'sdelay':d.filter(d<=600).mean(), 'topct':(C('pos')==2).mean(),
        'fast2':(C('gap')<=3).mean(), 'slow':C('gap').is_between(40,600).mean(),
        'org4d':((r<=600)&(age<=4)).sum(), 'diff4d':C('ad').filter(age<=4).n_unique(),
    }
    return agg(v,a,'v')


def user_phone(p,t):
    age=(t*DAY-C('t'))/DAY
    return agg(p,{'':pl.len(), 'ads':cnt('ad'), 'cats':cnt('cat'), 'days':cnt('d'),
              'rec':age.min(), 'price':mean('price'), '1d':(age<=1).sum(), '4d':(age<=4).sum()},'p')


def by_day(s,v,t):
    a=s.group_by('u','d').agg(pl.len().alias('ns'),sum_('y'),sum_('eh'),sum_('fresh'),cnt('cat'),sum_('n1'))
    b=v.group_by('u','d').agg(pl.len().alias('nv'),cnt('ad'),(C('rdelay')<=600).sum().alias('org'))
    f=a.join(b, on=['u','d'],how='full',coalesce=True).fill_null(0).sort('u','d')
    a={'ad':pl.len(), 'swo':((C('ns')>0)&(C('nv')==0)).sum(), 'vwo':((C('ns')==0)&(C('nv')>0)).sum(),
       'twoy':(C('y')>=2).sum(), 'manys':(C('ns')>=10).sum(), 'manyv':(C('nv')>=25).sum(),
       'pairs':(C('d').diff()==1).sum(), 'since':t-1-C('d').max()}
    for col in ['ns','nv','ad','org','y','eh','fresh','cat']:
        c=C(col)
        a[col+'max']=c.max()
        a[col+'last']=c.last()
        a[col+'prev']=c.tail(3).mean()
        a[col+'avg']=c.mean()
    return agg(f,a,'d')


def cat_features(s,v):
    # category priors estimated using only history up to this feature cutoff
    q=s.group_by('cat').agg(pl.len().alias('n'),sum_('y'), sum_('eh'),cnt('u'),mean('h'))
    q=q.with_columns((C('n')/(C('u')+5)).alias('npu'),
        ((C('y')+20)/(C('n')+2000)).alias('ctr'),((C('y')+20)/(C('u')+200)).alias('ypu'))
    q=q.select('cat','npu','ctr','ypu')
    a={k:mean(k) for k in ('npu','ctr','ypu')}
    a['ctr_sum']=sum_('ctr')
    return (agg(s.join(q,on='cat',how='left'),a,'sc_'),
            agg(v.join(q,on='cat',how='left').fill_null(0),a,'vc_'))


def ratios(z,t):
    a={}
    s,v,p,y=z.s,z.v,z.p,z.sy
    a['warm']=(s>0).astype(float)
    a['seen']=((s+v+p)>0).astype(float)
    a['history']=float(t)
    a['y_ps']=(y+.35)/(s+35)*100
    a['y_pi']=(y+.5)/(z.simps+85)*170
    a['y_pf']=(y+.45)/(z.sfresh+25)*55
    a['y_pe']=(y+.55)/(z.se*.8+.55)
    a['y_pe2']=(y+1.5)/(z.se*.8+1.5)
    a['y_ph']=(y+.5)/(z.shs*.6+.5)
    a['y_pv']=(y+.5)/(v+100)*200
    a['y_pd']=y/(z.sdays+1)
    a['y_pa']=y/(z.sage+2)
    a['e_pa']=z.se/(z.sage+2)
    a['y_phist']=y/t
    a['e_phist']=z.se/t
    a['y_pe4']=(z.sy4d+.3)/(z.se4d*.8+.3)
    a['y_ps4']=(z.sy4d+.3)/(z.s4d+30)*100
    a['v_ps']=(v+5)/(s+2)
    a['v_ps4']=(z.v4d+5)/(z.s4d+2)
    a['p_pv']=(p+.5)/(v+10)*20
    a['p_ps']=(p+.5)/(s+5)*10
    a['org_ps']=(z.vorganic+1)/(s+7)*7
    a['org_pv']=(z.vorganic+1)/(v+15)*15
    a['org_pn']=(z.vorganic1+1)/(z.sn1+12)*12
    a['prom_pn']=(z.vorganic2+.5)/(z.sn2+12)*24
    a['y_org']=(y+.4)/(z.vorganic+6)*15
    a['vmin_ps']=(z.vinmin+1)/(s+2)
    a['vmin_pv']=z.vinmin/(v+1)
    a['v10m_ps']=(z.vin10min+2)/(s+2)
    a['vsame_ps']=(z.vsame+2)/(s+2)
    a['v10m_pv']=z.vin10min/(v+1)
    a['vsame_pv']=z.vsame/(v+1)
    a['fresh_ps']=z.sfresh/(s+0.1)
    a['fresh_pi']=z.sfresh/(z.simps+0.1)
    a['fresh_hd']=z.sfreshh/(z.sfresh+0.1)
    a['q_ps']=z.snq/(s+0.1)
    a['y_pfreq']=(y+.5)/(z.scats+5)*10
    a['match_v']=z.vsame/(z.vin10min+1)
    a['growth_y']=(z.sy4d+1)/(y+2)
    a['growth_e']=(z.se4d+.5)/(z.se+1)
    a['growth_s']=(z.s4d+3)/(s+6)
    a['growth_v']=(z.v4d+5)/(v+10)
    a['days_ratio']=(z.vdays+1)/(z.sdays+1)
    for k in ['v','s']:
        def f(n): return z[k+n]
        a[k+'_pd']=f('')/(f('days')+.1)
        a[k+'_psess']=f('')/(f('sessions')+.1)
        a[k+'_pa']=f('')/(f('age')+1)
        a[k+'_phist']=f('')/t
        a[k+'_days']=f('days')/(f('age')+1)
        a[k+'_density']=f('days')/(f('span')+1)
        a[k+'_dur']=f('duration')/(f('')+1)
        a[k+'_pcat']=f('')/(f('cats')+.1)
        a[k+'_pcatd']=f('cats')/(f('days')+.1)
        a[k+'_pr']=f('rec')/(f('age')+1)
        a[k+'_pdur']=f('duration')/(f('days')+1)
        a[k+'_ips']=f('ips')/(f('days')+1)
    a['v_latest']=((z.vrec<z.srec)&(v>0)).astype(float)
    a['s_newer']=((z.sage<z.vage)&(s>0)).astype(float)
    return pd.concat([z, pd.DataFrame(a,index=z.index)],axis=1)


def at_time(frames,t):
    s,v,p=[frames[k].filter(C('d')<t) for k in ('sr','visits','phones')]
    parts=[static_features(frames['agents']), user_search(s,t),user_view(v,t),user_phone(p,t), by_day(s,v,t), *cat_features(s,v)]
    z=pd.concat([x.to_pandas().set_index('u') for x in parts],axis=1).astype('float32').fillna(0)
    return ratios(z,t).astype('float32')


