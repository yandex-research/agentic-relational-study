"""Ad popularity, interest changes, time patterns and browsing depth."""
import numpy as np
import polars as pl
from polars import col as C
import pandas as pd
from features import cnt, sum_, mean, agg
from events import DAY


def ad_features(v,s,p,t):
    # Summaries learned from other people's activity with the same listings.
    v=v.select('u','t','ad','cat','region','price','title_len','anum','delay','rdelay')
    va=v.group_by('ad').agg(cnt('u').alias('viewers'),pl.len().alias('views'),C('t').min().alias('ft'), C('t').max().alias('lt'))
    pa=p.group_by('ad').agg(cnt('u').alias('phones'))
    aa=va.join(pa,on='ad',how='left').fill_null(0)
    vw=v.join(aa,on='ad',how='left',maintain_order='left')
    x=C('viewers'); y=C('views');tel=C('phones');age=C('t')-C('ft');last=C('lt')-C('t')
    a={'avg':x.mean(),'max':x.max(),'med':x.median(), 'avglog':x.log().mean(), 'repeat':(y/x).mean(),
       'pop':(x>3).mean(),'pop10':(x>10).mean(), 'only':(x==1).mean(), 'rep':(x==1).filter(y>=3).mean(),
       'first':(age==0).mean(),'last':(last==0).mean(),'old':age.mean()/DAY, 'anyold':(age>DAY).mean(),
       'poplate':x.tail(10).mean(), 'p':tel.mean(), 'any':(tel>0).mean(), 'pp':(tel/(x+1)).mean(),
       'p2':(tel>=2).mean(), 'popular':x.filter(C('rdelay')<600).mean()}
    return agg(vw,a,'ad_')


def interest(s,v,p,t):
    # How much of the user's activity is in categories with contextual ads?
    sv=s.group_by('u','cat').agg(pl.len().alias('n'),sum_('y'),sum_('eh'),cnt('d').alias('days'),
          C('t').min().alias('first'), C('t').max().alias('last'),sum_('n1'),sum_('n2'),sum_('fresh'),mean('price').alias('pr'))
    vw=v.group_by('u','cat').agg(pl.len().alias('nv'),cnt('ad').alias('av'),cnt('d').alias('vd'),
          mean('price').alias('vp'),C('price').std().alias('std'), mean('title_len').alias('tl'),
          C('t').min().alias('fview'),C('t').max().alias('lview'), (C('rdelay')<300).sum().alias('org'))
    ph=p.group_by('u','cat').agg(pl.len().alias('np'))
    d=sv.join(vw,on=['u','cat'],how='full',coalesce=True).join(ph,on=['u','cat'],how='left').fill_null(0)
    n=C('n');nv=C('nv');yc=C('y');days=C('days');vd=C('vd');ps=C('pr');pv=C('vp');age=t*DAY-C('last')
    both=(n>0)&(nv>0)
    a={'ab':both.sum(),'nab':(n>0).sum(),'share_s':n.filter(both).sum()/n.sum(),
       'share_v':nv.filter(both).sum()/(nv.sum()+.1),'n_v':nv.filter(both).sum(),'n_s':n.filter(both).sum(),
       'day_s':days.sum(),'day_v':vd.sum(), 'day_v1':vd.filter(n>0).sum(),'day_s1':days.filter(nv>0).sum(),
       'max_ratio':(nv/(n+1)).filter(both).max(), 'max_days':days.max(), 'mean_days':days.filter(n>0).mean(),
       'n2cats':(n>=5).sum(),'n3cats':(n>=20).sum(),'v2cats':(nv>=10).sum(),
       'yn2':n.filter(yc>0).sum(),'yv':nv.filter(yc>0).sum(),'ymax':yc.max(),
       'elast':C('eh').sort_by('last').last(),'nlast':n.sort_by('last').last(),'dlast':days.sort_by('last').last(),
       'nvlast':nv.sort_by('last').last(),'vlast':nv.sort_by('lview').last(),
       'nv_w':(nv*n).sum()/((nv.sum()+.1)*(n.sum()+.1)),
       'n_reg':n.filter(days>1).sum()/(n.sum()+.1),'v_reg':nv.filter(vd>1).sum()/(nv.sum()+.1),
       'n4':n.filter(age<4*DAY).sum(), 'v4':nv.filter(age<4*DAY).sum(),
       'varp':C('std').max(), 'varw':(C('std')*nv).sum()/(nv.sum()+.1),
       'varw2':(C('std')*n).sum()/(n.sum()+.1),
       'diff':(ps-pv).abs().filter(both).mean(), 'above':(ps>pv+.5).filter(both).mean(),
       'p_any':C('np').filter(both).sum(), 'pmax':C('np').max(),
       'wo_phones':nv.filter(C('np')==0).sum(), 'ratio':(C('fresh')/(n+1)).filter(n>0).mean()}
    return agg(d,a,'inter_')


def seasonality(df,t,k):
    # overlap of upcoming days of the week and user history, recent vs old
    workt=[0,1,6,7,8,9,14,15,16,21,22]
    fweek=C('d').is_in(workt)
    dw=(C('d')-t)%7
    a={}
    for col,name in [('n','n'),('y','y'),('eh','e')][:3 if k=='s' else 1]:
        x=C(col); tot=x.sum()
        for lag,label in [(dw<4,'same'),(dw<2,'first'),(dw>=4,'other'),((C('d')>=t-7)&(dw<4),'last')]:
            a[name+label]=x.filter(lag).sum()
        a[name+'ratio']=x.filter(dw<4).sum()/(tot+.05)
    a['hol']=fweek.mean(); a['same']=(dw<4).sum();a['first2']=(dw<2).mean()
    a['rec']=C('n').tail(2).sum()/(sum_('n')+1)
    a['restart']=C('d').diff().max();a['full']=C('d').diff().mean()
    a['pace']=mean('n')/(C('n').std()+2);a['ramp']=C('n').last()/(mean('n')+1)
    a['depth']=C('n').median();a['median']=C('elapsed').median()
    a['high']=(C('n')>=10).mean();a['lastwrk']=C('n').filter(~fweek).mean();a['lasthol']=C('n').filter(fweek).mean()
    q=df.group_by('u','d').agg(pl.len().alias('n'),((C('t').max()-C('t').min())/60).alias('elapsed'),
                                   *([sum_('y'),sum_('eh')] if k=='s' else [])).sort('u','d')
    return agg(q,a,'wk'+k+'_')


def position_behavior(s,v,t):
    # classify visits relative to preceding searches and other listing views
    vv=v.with_columns((C('t')-C('delay')).alias('search'))
    a=vv.group_by('u','search').agg(pl.len().alias('nv'),(C('delay')<60).sum().alias('in1'),
      (C('delay')<300).sum().alias('in5'),(C('delay')<900).sum().alias('in15'),
      (C('rdelay')<=300).sum().alias('org'),(C('cat')==C('sc')).sum().alias('same'),
      C('delay').min().alias('earliest'),C('delay').max().alias('latest'))
    d=s.join(a,left_on=['u','t'],right_on=['u','search'],how='left',maintain_order='left').fill_null(0)
    x=C('in5');o=C('org');same=C('same');p=C('in1');y=C('y');eh=C('eh');q=(x>0)&(same>0)
    b={'active':(x>0).sum(), 'pa':(x>0).mean(), 'pa1':(p>0).mean(), 'pa15':(C('in15')>0).mean(),
       'many':(x>=3).sum(),'manyp':(x>=3).mean(),'many1':(p>=3).sum(),'many1p':(p>=3).mean(),
       'org':(o>0).sum(), 'orgp':(o>0).mean(), 'manyorg':(o>=2).sum(),
       'pagetop':x.max(),'top1':p.max(), 'manymax':o.max(),'manyratio':(x>=3).sum()/((x>0).sum()+2),
       'same':q.sum(), 'samep':q.mean(), 'same3':((same>=3)&(x>=3)).mean(),
       'sp':(same>0).mean(), 'ymatch':y.filter(q).sum(),
       'ye':y.filter((o>0)).sum(), 'y0':y.filter(x==0).sum(), 'f0':C('fresh').filter(x==0).sum(),
       'yeh':eh.filter(q).sum(), 'oeh':eh.filter(o>0).sum(), 'active_eh':eh.filter(x>0).sum(),
       'mh':C('h').filter(q).mean(), 'fh':C('h').filter(o>0).mean(),
       'vspeed':C('earliest').filter(q).mean(), 'ospd':C('earliest').filter(o>0).mean(),
       'fast':(C('earliest')<10).filter(x>0).mean(), 'fast1':(C('earliest')<5).filter(x>0).mean(),
       'top':((C('n1')>0)&(x>0)).sum(),'any':((x>0)|(y>0)).sum(),
       'ad':((x>0)&(C('n2')>0)).sum(), 'zy':((o==0)&(y==0)).mean()}
    return agg(d,b,'pb_')


def spells(s,v,t):
    # Characteristics of sequences of searching the same category, short vs deep comparison
    def runs(df,issearch):
        q=df.with_columns(((C('gap').is_null())|(C('gap')>1800)|(C('change')>0)).fill_null(True).cum_sum().alias('spell'))
        a=q.group_by('u','spell').agg(pl.len().alias('n'),(C('t').max()-C('t').min()).alias('duration'),
                     *([sum_('eh'),sum_('y'),sum_('fresh')] if issearch else []))
        b={'count':pl.len(), 'avg':mean('n'),'max':C('n').max(),'long':(C('n')>=6).sum(),
           'deep':(C('n')>=15).sum(),'dev':C('n').std(),'span':mean('duration'), 'maxspan':C('duration').max(),
           'single':(C('n')==1).mean()}
        if issearch:
            b.update({'ey':mean('eh'),'my':C('y').max(),'high':(C('eh')>=.2).sum(),
                'ystreak':(C('y')>=2).sum(),'fresh':mean('fresh')})
        return agg(a,b,'spl'+('s' if issearch else 'v')+'_')
    return [runs(s,True),runs(v,False)]


def intensity(f,t):
    # Same time of day and location consistency, and late activity
    age=t*DAY-C('t'); g=C('gap'); hr=C('t')%DAY//3600
    return {'cnt':pl.len(),'last30':(age<1800).sum(), 'last10':(age<600).sum(), 'span2':age.min(),
         'hr':hr.median(),'hrstd':hr.std(),'late':(hr>=21).mean(),'lunch':hr.is_between(12,14).mean(),
         '5min':(C('t')//300).n_unique(),'min':(C('t')//60).n_unique(),
         'quick':(g<=1).sum(),'quickp':(g<=1).mean(), 'double':(g==0).mean(),
         'burst':((C('t')-C('t').shift(3))<=12).mean(), 'tmin':(C('t')-C('t').shift(3)).min(),
         'veryfast':(g<=5).sum()/((g<=60).sum()+2), 'high':(g<=10).sum()/((g<=30).sum()+1),
         'speed':(g<=30).sum()/((g<=120).sum()+1), 'ip_ch':(C('ip')!=C('ip').shift()).mean()}


def more(frames,t,z):
    s,v,p=[frames[k].filter(C('d')<t) for k in ('sr','visits','phones')]
    parts=[ad_features(v,s,p,t), interest(s,v,p,t),seasonality(s,t,'s'),seasonality(v,t,'v'),
         position_behavior(s,v,t),*spells(s,v,t),agg(s,intensity(s,t),'s_i'),agg(v,intensity(v,t),'v_i')]
    b=pd.concat([x.to_pandas().set_index('u') for x in parts],axis=1).reindex(z.index).fillna(0)
    return b.astype('float32').replace([np.inf,-np.inf],0).clip(lower=0)
