"""More specific features: rate of use of listings, segment norms, intensity of sessions."""
import numpy as np
import pandas as pd
import polars as pl
from polars import col as C
from events import DAY
from features import agg, cnt, mean, sum_, CARS, NO_ADS


def sessions(s,v,t):
    # Sessions after merging searches with listing views.
    a=pl.concat([s.select('u','d','t','ip','cat','parent','y','n1','eh','fresh',pl.lit(1).alias('search')),
                 v.select('u','d','t','ip','cat','parent','ad',pl.lit(0).alias('search'),(C('rdelay')<=600).alias('org'))],
                how='diagonal').sort('u','t','search')
    a=a.with_columns((C('t').diff().over('u').fill_null(2000)>1800).cum_sum().alias('sess'))
    b=a.group_by('u','sess').agg(
        C('t').min().alias('start'),C('t').max().alias('stop'),
        ((C('t').max()-C('t').min())/60).alias('duration'),
        sum_('search').alias('ns'), (pl.len()-sum_('search')).alias('nv'),
        cnt('cat').alias('nc'),cnt('parent').alias('nf'),sum_('y'),sum_('eh'),sum_('fresh'),sum_('org'),
        cnt('ad').alias('nad'),(C('search').diff()!=0).sum().alias('flip')
    ).sort('u','sess')
    h=C('ns')>0
    k=C('nv')>0
    out={'n':pl.len(), 'nsv':(h&k).sum(), 'nsa':(h&~k).sum(), 'nvonly':(~h).sum(),
         'small':((C('ns')+C('nv'))<=3).mean(),'long':(C('duration')>10).mean(),
         'gmed':(C('start')-C('stop').shift()).median(), 'gmin':(C('start')-C('stop').shift()).min(),
         'y':(C('y')>0).sum(), 'ysm':(C('y')>1).sum(), 'old':((t*DAY-C('stop'))/DAY).min(),
         'searched':h.mean(), 'v_wns':C('nv').filter(~h).sum(),
         'v_ws':C('nv').filter(h).sum(), 's_wv':C('ns').filter(k).sum(), 'nflip':sum_('flip')}
    for c in ('ns','nv','nc','y','eh','fresh','org','duration','flip'):
        x=C(c)
        out[c+'_max']=x.max()
        out[c+'_mean']=x.mean()
        out[c+'_last']=x.last()
        out[c+'_if']=x.filter(h).mean()
    return agg(b,out,'ses_')


def speed(f,prefix):
    g=C('gap')
    a={}
    valid=g<=900
    for k in [3,10,25,60,180]:
        a['gap'+str(k)]=(g<=k).sum()/(valid.sum()+1)
    a['interact']=(g<=15).sum()
    a['gaplog']=g.filter(valid).log1p().mean()
    a['med']=g.filter(valid).median()
    a['std']=g.filter(valid).log1p().std()
    a['dens']=valid.mean()
    a['sec']=g.filter(valid).sum()
    a['consec']=((g<=15)&(g.shift()<=15)).mean()
    for k in [5,10,30]:
        dt=C('t')-C('t').shift(k)
        a[f'peak{k}']=dt.min()
        a[f'burst{k}']=(dt<=k*30).sum()
    return agg(f,a,prefix)


def segments(s,v,t):
    # Learn which search and visit categories correspond to high click volume.
    xs=s.group_by('cat').agg(pl.len().alias('ns'),sum_('y').alias('ys'),cnt('u').alias('nus'),
                             sum_('fresh').alias('fr'),sum_('eh').alias('es'))
    xv=v.group_by('cat').agg(pl.len().alias('nv'),cnt('u').alias('nuv'),
                           (C('rdelay')<=600).sum().alias('org'),mean('price').alias('pr'))
    cv=xv.join(xs,on='cat',how='left').fill_null(0).with_columns(
        ((C('ys')+3)/(C('nv')+1000)*100).alias('pv'),
        ((C('es')+5)/(C('nv')+1000)*100).alias('epv'),
        ((C('ns')+100)/(C('nv')+1000)).alias('spv'),
        ((C('org')+10)/(C('nv')+200)).alias('opv'))
    v2=v.join(cv.select('cat','pv','epv','spv','opv','pr'),on='cat',how='left',maintain_order='left')
    out={}
    for k in ['pv','epv','spv','opv']:
        out[k]=mean(k)
        out[k+'sum']=sum_(k)
        out[k+'last']=C(k).tail(10).mean()
    out['pv4']=C('pv').filter(C('d')>=t-4).sum()
    out['relative']=(C('price')-C('pr')+5).mean()
    out['diff_price']=(C('price')-C('pr')).abs().mean()
    out['cheap']=(C('price')<C('pr')-.5).mean()
    out['expensive']=(C('price')>C('pr')+.5).mean()
    out['price0']=(C('price')==0).mean()
    out['adelig']=(C('spv')>.02).mean()
    out['eligible']=C('price').filter(C('spv')>.02).mean()
    out['speedelig']=C('gap').filter((C('spv')>.02)&(C('gap')<=900)).log1p().mean()
    return agg(v2,out,'seg_')


def focus(f,k,t,prefix):
    # Intensity and diversity across categories/locations
    a=f.group_by('u',k).agg(pl.len().alias('n'),C('t').max().alias('end'),C('t').min().alias('start'),
              (C('d')>=t-4).sum().alias('last'),cnt('d').alias('nd'))
    c=C('n'); share=c/c.sum()
    out={'max':share.max(),'conc':(share**2).sum(),'ent':c.entropy(),
         'top':c.max(),'last':c.sort_by(C('end')).last(),'most_days':C('nd').max(),
         'repeats':(C('nd')>=2).sum(),'new':(C('n')==C('last')).sum(),
         'stable':C('last').filter(C('n')>C('last')).sum(),
         'latest':(C('end').max()-C('end').sort_by(c).last())/DAY}
    return agg(a,out,prefix)


def browse(s,v,t):
    active=(C('rdelay')<=300)
    organic=(C('typ')==1)&active
    prom=(C('typ')==2)&active
    a={'prom':prom.sum(),'organic':organic.sum(),'promu':C('ad').filter(prom).n_unique(),
       'promdays':C('d').filter(prom).n_unique(), 'promfast':(prom&(C('rdelay')<=30)).sum(),
       'promall':(C('typ')==2).sum(),'pr1':((C('typ')==2)&(C('rdelay')<=1200)).sum(),
       'match':(C('parent')==C('sp')).mean(), 'repeat':((C('anum')>1)&active).sum(),
       'days':C('d').filter(active).n_unique(), 'slots':cnt('pos'),
       'near':(C('delay')<=20).sum(),'nearer':(C('delay')<=8).sum(), 'medium':C('delay').is_between(21,90).sum(),
       'same':((C('delay')<=300)&(C('cat')==C('sc'))).mean(),
       'near_repeat':((C('anum')>1)&(C('delay')<=300)).sum(),
       'visits':C('ad').filter(C('delay')<=300).n_unique(),
       'vfast':((C('gap')<15)&(C('delay')<=300)).sum(),
       'vslow':((C('gap')>45)&(C('delay')<=300)).sum(),
       'gap':C('gap').filter((C('delay')<=300)&(C('gap')<=300)).log1p().mean(),
       'long_after':(C('delay')>3600).sum(), 'delayed':C('delay').is_between(300,3600).sum(),
       'elapsed':C('rdelay').filter(active).log1p().mean(), 'near_org':(C('rdelay')<=20).sum(),
       'n2':((C('pos')==2)&active).sum(), 'bottom':((C('pos')>2)&active).sum()}
    return agg(v,a,'act_')


def time_pref(s,v,t):
    # Behaviour on non-business vs business days (including Russian May holidays).
    wkdays=[0,1,6,7,8,9,14,15,16,21,22]
    h=(C('d').is_in(wkdays))
    wd_n=sum(d not in wkdays for d in range(t))
    we_n=t-wd_n
    parts=[]
    for f,k,cs in [(s,'s',['y','eh','fresh']),(v,'v',[])]:
        a={}
        cols=[(c,C(c)) for c in cs]+[('n',C('t').is_not_null())]
        for name,c in cols:
            x=c.filter(h).sum(); w=c.filter(~h).sum()
            a[name+'we']=x/(we_n+1)
            a[name+'wd']=w/(wd_n+1)
            a[name+'ratio']=x/(x+w+1)
        a['late']=((C('t')%DAY//3600>=20)|(C('t')%DAY//3600<=5)).mean()
        a['workday']=C('d').filter(~h).n_unique()
        a['weekend']=C('d').filter(h).n_unique()
        a['timespread']=(C('t')%DAY//3600).n_unique()
        a['timesd']=(C('t')%DAY//3600).std()
        a['totalweek']=C('d').filter(h & (C('d')>=t-7)).n_unique()
        parts.append(agg(f,a,'time_'+k))
    return parts


def cohorts(s,v,z):
    # User's main segment, and norms for users with the same main segment.
    # Priors are formed using only past data (not task labels).
    out={}
    # compare aggregate behaviour of users as a whole (conditional on having any searches)
    values=pd.DataFrame({'y':z.sy,'n':z.s,'v':z.v,'e':z.se,'warm':z.warm,'seen':z.seen,
                   'active':z.sdays,'ay':(z.sy>0).astype(float),'multi':(z.sy>1).astype(float),
                   'pr':z.vorganic2,'logn':np.log1p(z.s),'searchday':z.s_pd,'auto':z.sauto},index=z.index)
    vs=v.group_by('u').agg(*[C(k).mode().min() for k in ['cat','region','loc']]).to_pandas().set_index('u')
    ss=s.group_by('u').agg(C('cat').mode().min()).to_pandas().set_index('u')
    for key,k in [('vcat',vs.cat),('scat',ss.cat),('loc',vs['loc']),('reg',vs.region),('agent',z.agent),('family',z.family),('os',z.os)]:
        c=values.groupby(k).transform('sum')-values
        scale=100 if key in ['vcat','scat'] else 450
        def ratio(n,d,prior):
            v=values[n].sum()/max(1.,values[d].sum())
            return (c[n]+v*prior)/(c[d]+prior)/v
        if key in ['vcat','scat','loc','reg']:
            out[key+'users']=c.seen
            out[key+'search']=ratio('warm','seen',scale)
            out[key+'viewclick']=ratio('y','v',scale*65)
            out[key+'autop']=ratio('auto','warm',scale)
        out[key+'intense']=ratio('searchday','warm',scale)
        out[key+'sctr']=ratio('y','n',scale*25)
        out[key+'ey']=ratio('y','e',scale*.28)
        out[key+'rate']=ratio('y','warm',scale)
        out[key+'any']=ratio('ay','warm',scale)
        out[key+'multi']=ratio('multi','warm',scale)
        out[key+'day']=ratio('y','active',scale*3)
    return pd.DataFrame(out,index=z.index).add_prefix('co_').fillna(0)


def add_ratios(b,z):
    a={}
    a['vp_rate']=(z.sy+.7)/(.01*b.seg_pvsum+.7)
    a['vp_avg']=b.seg_pvsum/(z.vdays+1)
    a['s_per_seg']=(z.s+5)/(b.seg_spvsum+5)
    a['y_per_org']=(z.sy+.4)/(b.act_organic+5)*12
    a['clicks']=z.sy+b.act_prom
    a['prom_rate']=(b.act_prom+.3)/(z.sn2+12)*40
    a['prom_per_v']=b.act_prom/(z.v+10)*100
    a['prom_or_y']=(z.sy+b.act_prom+.6)/(z.s+35)*60
    a['all_actions']=z.sy+b.act_prom+.15*b.act_organic
    a['all_actions_pv']=(a['all_actions']+.7)/(b.seg_pvsum+40)*60
    a['s_duration']=b.spd_ssec/(z.s+2)
    a['v_duration']=b.spd_vsec/(z.v+2)
    a['v_burst']=b.spd_vburst5/(z.v+2)
    a['rate_near']=b.act_near/(z.s+1)
    a['prom_frac']=(b.act_prom+.1)/(b.act_organic+2)
    a['activity_wv']=b.ses_s_wv/(z.s+2)
    a['active_vs']=b.ses_v_ws/(z.v+2)
    a['active_v_s']=b.ses_v_ws/(z.s+2)
    a['flips_s']=b.ses_nflip/(z.s+2)
    a['flips_v']=b.ses_nflip/(z.v+2)
    return pd.DataFrame(a,index=z.index).add_prefix('der_')


def extras(frames,t,z):
    s,v=[frames[k].filter(C('d')<t) for k in ('sr','visits')]
    parts=[speed(s,'spd_s'),speed(v,'spd_v'),sessions(s,v,t),segments(s,v,t),
           focus(s,'cat',t,'focus_s'),focus(v,'cat',t,'focus_v'),focus(v,'ad',t,'focus_ad'),
           browse(s,v,t),*time_pref(s,v,t)]
    b=pd.concat([x.to_pandas().set_index('u') for x in parts],axis=1).reindex(z.index).fillna(0)
    return pd.concat([b,cohorts(s,v,z),add_ratios(b,z)],axis=1).astype('float32').fillna(0)
