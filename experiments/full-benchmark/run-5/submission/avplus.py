"""Short-session, repeated exposure and contextual conversion features."""
from common import *
C=pl.col
U='UserID';A='AdID'; K='IsClick';G='CategoryID';L='LocationID';H='HistCTR'

def agg(df,key,prefix,exprs):
    z=df.group_by(key).agg(exprs)
    return z.rename({c:prefix+c for c in z.columns if c!=key})

def stats(cols,func='mean max last'):
    return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def make(D,v,s,h,T):
    # Hard negatives in visits are often short sessions, or isolated
    # repeat views of the same listing. Measure both across sessions and
    # across days. Separate users checking on a single listing.
    v=v.select(U,A,L,G,'day','t','sid','hour','IPID','gap','pr').sort(U,'t',A,'IPID')
    z=D.scan('UserInfo').select(U,'UserAgentID').sort(U).collect()
    for tag,df in [('q',s),('b',v)]:
        q=tag=='q'
        d=df.group_by(U,'sid').agg([pl.len().alias('n'),C('t').max().alias('t'),C('t').min().alias('start'),C('hour').first().alias('h'),C('day').first().alias('day'),
             C(G).n_unique().alias('different'),C(L).n_unique().alias('cities'),C('gap').first().alias('pause'),
             *([C('k').sum().alias('clicks'),C('exp').sum().alias('exp'),C('qid').n_unique().alias('uniq')] if q else [C(A).n_unique().alias('uniq'),C('pr').std().alias('pstd')])]).sort(U,'sid')
        d=d.with_columns((C('t')-C('start')).mul(86400).alias('len'),(C('n')==1).alias('one'),(C('n')<=3).alias('few'),(C('uniq')==1).alias('single'),(C('uniq')>=5).alias('many'),
                      (C('uniq')/C('n')).alias('spread'),(C('n')>C('uniq')).alias('repeat'),(C('different')>=2).alias('tour'),(C('pause')<=14400).alias('near'),
                      ((C('n')>=6)&(C('different')==1)).alias('deep'),(C('h')>=21).alias('late'))
        terms=stats('n len different cities uniq spread','min mean median max std last')+stats('one few single many repeat tour near deep late','mean sum last')
        if q:
            terms+=stats('exp clicks')+[(C('clicks')>1).mean().alias('mult'),(C('clicks')>0).sum().alias('clicked'),
                    (C('n').filter(C('clicks')>0).mean()).alias('length_click'),C('exp').filter(C('clicks')>0).mean().alias('expected_click')]
        else:terms+=stats('pstd')
        for k in [1,3,7]:
            sel=C('day')>=T-k
            for col in ['single','one','n','uniq']:
                terms.append(C(col).filter(sel).mean().alias(col+str(k)))
        d=agg(d,U,tag+'_s',terms)
        z=z.join(d,on=U,how='left')
    # Listing repeat ratios and visits grouped by ad over several days.
    lists=v.group_by(U,A).agg(pl.len().alias('cnt'),C('day').n_unique().alias('days'),C('sid').n_unique().alias('sessions'),C('t').max().alias('latest'))
    lists=lists.sort(U,'latest').with_columns((C('days')>1).alias('repeat'),(C('cnt')>1).alias('revisit'),(C('sessions')>1).alias('ses'))
    z=z.join(agg(lists,U,'lists',stats('cnt days sessions repeat revisit ses')+[(C('cnt').max()/C('cnt').sum()).alias('share'),(C('days').max()/C('days').sum()).alias('topday')]),on=U,how='left')
    # Cross-modal counts and conversion on distinct days
    dv=v.group_by(U,'day').agg(pl.len().alias('visits'),C(A).n_unique().alias('unique'),C('t').min().alias('first'),C('t').max().alias('last'),C('sid').n_unique().alias('sessions'))
    ds=s.group_by(U,'day').agg(pl.len().alias('searches'),C('k').sum().alias('clicks'),C('exp').sum().alias('exp'),C('t').min().alias('sfirst'),C('t').max().alias('slast'))
    days=dv.join(ds,on=[U,'day'],how='full',coalesce=True).sort(U,'day')
    days=days.with_columns((C('unique')<=1).alias('one'),(C('unique')<=3).alias('few'),(C('unique')>=10).alias('many'),(C('first')<C('sfirst')).alias('direct'),(C('last')>C('slast')).alias('ends'),
             ((C('clicks')>0)&C('visits').is_not_null()).alias('also'),(C('visits').is_null()).alias('onlyq'),C('searches').is_null().alias('onlyv'),
             (C('visits')/(C('searches').fill_null(0)+1)).alias('ratio'),(C('first')-C('sfirst')).abs().mul(3600).alias('delay'))
    terms=stats('many few one direct ends ratio sessions visits unique delay onlyq onlyv also','mean last')+stats('ratio visits unique','min median')
    for k in [3,6,10]:
        sel=C('day')>=T-k
        for col in ['one','few','onlyq','onlyv','unique','direct']:
            terms.append(C(col).filter(sel).mean().alias(col+str(k)))
    z=z.join(agg(days,U,'day',terms),on=U,how='left')
    # Category and location-level context. Use the user's mean across
    # listings rather than only the last viewed category number.
    for tag,df in [('view',v),('search',s)]:
        g=df.group_by(U,G).agg([pl.len().alias('qty'),C('day').n_unique().alias('days'),C('t').max().alias('t'),
           *([C(A).n_unique().alias('cnt')] if tag=='view' else [C('k').sum().alias('k'), C('exp').sum().alias('exp'),C('n3').sum().alias('impr')])])
        e=[pl.len().alias('users'),C('qty').sum().alias('volume'),C('days').mean().alias('avgdays'),(C('qty')==1).mean().alias('single')]
        if tag=='view':e.extend([(C('cnt')<=1).mean().alias('one'), (C('cnt')/C('qty')).mean().alias('repeats')])
        else:e.extend([(C('k').sum()/(C('impr').sum()+100)).alias('ctr'),(C('k')>0).mean().alias('clicked'),(C('exp')/(C('qty')+.1)).mean().alias('expected')])
        cats=g.group_by(G).agg(e); feats=cats.columns[1:]
        g=g.join(cats,on=G).sort(U,'t')
        vals=stats(' '.join(feats),'last mean')+[(C(col)*C('qty')).sum().truediv(C('qty').sum()).alias(col+'_w') for col in feats]
        z=z.join(agg(g,U,tag,vals),on=U,how='left')
        dev=df.group_by(U,'IPID').agg(C('day').n_unique().alias('days'),C('t').max().alias('last')).with_columns(pl.len().over('IPID').alias('perip')).sort(U,'last')
        z=z.join(agg(dev,U,tag+'ip',stats('perip days')),on=U,how='left')
    # Repeat exposures to context ads; comparing observed and expected clicks
    # conditional on position and user's exposure mix.
    ha=h.group_by(U,A).agg(pl.len().alias('n'),C('ch').sum().alias('exp'),C(K).sum().alias('k'),C('day').n_unique().alias('days'),C('t').max().alias('seen'))
    va=ha.group_by(A).agg(pl.len().alias('people'),C('n').sum().alias('na'),C('k').sum().alias('ka'),C('exp').sum().alias('pa'))
    ha=ha.join(va,on=A).with_columns(((C('ka')-C('k')+.6+C('pa'))/(2*C('na')-C('n')+70)).alias('rate'),(C('n')>2).alias('common'),(C('days')>1).alias('many')).sort(U,'seen')
    z=z.join(agg(ha,U,'ads',stats('n exp k days rate common many people')+[(C('rate')*C('n')).sum().alias('expected'),C('k').sum().alias('actual'),
        C('rate').filter(C('k')>0).mean().alias('clicked'),C('n').filter(C('k')>0).mean().alias('times')]),on=U,how='left')
    z=z.with_columns(((C('adsactual')+.4)/(C('adsexpected')+.6)).alias('userprop'))
    return z.sort(U).drop(U).cast(pl.Float32)
