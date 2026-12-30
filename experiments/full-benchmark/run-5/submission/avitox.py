"""Additional context about browsing frequency and ad delivery."""
import polars as pl
C=pl.col
U='UserID';A='AdID'; K='IsClick';G='CategoryID';L='LocationID';H='HistCTR'

def extra_visitors(z,v,s,h,p,T):
    # Recent intensity, time of day and weekly periodicity. Estimate the
    # fraction of days/sessions in which a user goes beyond a single listing.
    for key,df in [('v',v),('s',s)]:
        lag=T-C('t')
        ex=[(1/(lag+.25)).sum().alias('pow'),(-lag/4).exp().sum().alias('decay'),C('gap').filter(C('gap')<1800).median().alias('typgap'),
            (C('gap')<=4).mean().alias('instant'),(C('gap')<=60).mean().alias('quick'),(C('gap')>3600).sum().alias('longbreak'),
            C('dwell').filter(C('dwell')>0).mean().alias('engaged'),(C('hour')<7).mean().alias('night'),(C('hour')>20).mean().alias('late'),
            (C('t')>T-.25).sum().alias('evening'),(C('t')>T-.012).sum().alias('last20'),
            C('IPID').n_unique().alias('nip'),(C('IPID')!=C('IPID').shift()).sum().alias('switch'),
            (C('day')>=T-3).sum().alias('n3'),C('day').n_unique().truediv(T).alias('dailyfrac')]
        if key=='s':
            ex.extend([(C('k')>0).filter(C('day')>=T-3).sum().alias('k3'),(C('k')>0).filter(C('day')>=T-7).sum().alias('k7'),
                ((C('k')>0)*(-lag/4).exp()).sum().alias('kexp'),C('exp').filter(C('k')>0).mean().alias('ctrk'),
                (C('hasq')>0).filter(C('k')>0).mean().alias('hasqk')])
        w=df.group_by(U).agg(ex)
        z=z.join(w.rename({k:key+'_'+k for k in w.columns if k!=U}),on=U,how='left')
    # Behavior conditional on a search-active (or browse-active) day
    vd=v.group_by(U,'day').agg(pl.len().alias('v'),C(A).n_unique().alias('va'),C('sid').n_unique().alias('vsess'),C('dwell').sum().alias('vt'))
    sd=s.group_by(U,'day').agg(pl.len().alias('s'),C('k').sum().alias('k'),C('exp').sum().alias('exp'))
    d=vd.join(sd,on=[U,'day'],how='full',coalesce=True).fill_null(0).sort(U,'day')
    dv=C('v')>0; ds=C('s')>0
    d=d.with_columns((dv&ds).alias('both'),(C('va')<=1).alias('one'),(C('v')/ (C('s')+1)).alias('vs'),(C('s')/(C('v')+1)).alias('sv'),
        (C('k')>0).alias('ever'),(C('k')>1).alias('several'))
    f=d.group_by(U).agg([pl.len().alias('active'),C('both').mean().alias('fracboth'),C('both').sum().alias('joint'),
        C('both').filter(dv).mean().alias('vs_common'),C('both').filter(ds).mean().alias('sv_common'),
        C('one').mean().alias('zerone'),C('one').filter(dv).sum().alias('n_single'),C('one').filter(ds).mean().alias('s_zerone'),
        C('v').filter(ds).mean().alias('v_given_s'),C('s').filter(dv).mean().alias('s_given_v'),
        (C('ever')&C('both')).sum().alias('dualclick'),C('ever').filter(dv).mean().alias('ev_v'),C('ever').filter(ds).mean().alias('ev_s'),
        *((T-C('day').filter(m).max()).alias(k) for m,k in [(C('both'),'lastjoint'),(C('one'),'lastone'),(~C('one'),'lastgood'),(C('several'),'lastmulti')]),
        *[getattr(C(c),f)().alias(c+'xx'+f) for f in ['mean','last','max'] for c in ['vs','sv','exp','v','s','k']],
        *[((C('day')>=T-k)&C('both')).sum().alias('joint'+str(k)) for k in [3,7]],
        ((C('s')>=5)&C('ever')).sum().alias('deep'), (C('v')>=6).sum().alias('deepv'),(C('s')>=6).sum().alias('deeps')])
    z=z.join(f,on=U,how='left')
    # Expected click rate based on general response to the type of listing
    # rather than on the user's own clicks.
    h=h.with_columns((C('ch').sum().over(A)/(pl.len().over(A)+1)).alias('adctr'),pl.len().over(A).alias('adpop'),
         C('ch').mean().over(G).alias('categoryctr'),pl.len().over(G).alias('categorypop'))
    j=h.group_by(U).agg([*[(C(c).mean()).alias('x'+c) for c in ['adctr','adpop','categoryctr','categorypop']],
        C('adctr').sum().alias('sumrate'), C('ch').filter(C(K)>0).mean().alias('clicked'),
        C('adctr').filter(C(K)>0).mean().alias('aveclicked'),(C(K)*C('p1')).sum().alias('topclick')])
    z=z.join(j,on=U,how='left')
    c=lambda k:C(k).cast(pl.Float32).fill_null(0.)
    z=z.with_columns([((c('sk_sum')+.15)/(c('sumrate')+.3)).alias('smoothed_click'),
        ((c('sk_sum')+.4)/(c('sn')+30)).alias('propensity'),((c('sk_sum')+.28)/(c('sexp_sum')+.45)).alias('clickedrate'),
        (c('v_n3')/(c('vn')+1)).alias('rv3'),(c('s_n3')/(c('sn')+1)).alias('rs3'),
        (c('sday_n_unique')/(c('sfirst')+.6)).alias('shabit'),(c('vday_n_unique')/(c('vfirst')+.6)).alias('vhabit'),
        (c('sk_sum')/(c('vns')+3)).alias('k_sess'),(c('pn')/(c('vns')+3)).alias('p_sess'),
        (c('sn')/(c('sday_n_unique')+3)).alias('srate'),(c('vn')/(c('vday_n_unique')+3)).alias('vrate'),
        ((c('vn')+10)/(c('sn')+6)).alias('vsrate'),((c('vAdID_n_unique')+5)/(c('vday_n_unique')+2)).alias('adrate')])
    return z

def extra_ads(z,h,T):
    hr=C('hour')
    d=h.group_by(A).agg([
        (hr<=6).mean().alias('night'),(hr>=19).mean().alias('eve'),(hr<=13).mean().alias('daytime'),
        hr.n_unique().alias('hours'),(C('day')*24+hr).n_unique().alias('nhours'),
        (C('day')*24+hr).filter(C('day')>=T-3).n_unique().alias('nhours3'),
        (C('day')*24+hr).filter(C('day')>=T-1).n_unique().alias('nhours1'),
        (T-C('t')).min().alias('now'),(1/(T-C('t')+.2)).sum().alias('power'),(-(T-C('t'))/2).exp().sum().alias('recency'),
        ((C('day')>=T-7)&(C('day')<T-3)).sum().alias('weekly'),(C('t')>=T-.25).sum().alias('latest'),
        (T-C('t').filter(C(K)==1).max()).alias('lastclick'),C('day').filter(C(K)==1).n_unique().alias('clickdays'),C(H).filter(C(K)==1).mean().alias('clickedrate'),
        C(H).filter(C('day')>=T-2).max().alias('rctrhigh'),C(H).filter(C('day')>=T-2).n_unique().alias('nunictr'),
        C(H).filter(C('day')>=T-2).median().alias('rctrmed'),C(H).filter(C('day')>=T-2).std().alias('rctrstd')])
    for key in [G,L,U]:
        groups=h.group_by(A,key).len()
        d=d.join(groups.group_by(A).agg((C('len').max()/C('len').sum()).alias(key+'con'),(C('len').cast(pl.Float64)**2).sum().truediv(C('len').sum().cast(pl.Float64)**2).alias(key+'HHI')),on=A)
    z=z.join(d,on=A,how='left')
    z=z.with_columns([(C('n')/(C('nhours')+1)).alias('density'),(C('n3')/(C('nhours3')+1)).alias('density3'),
        (C('n1')/(C('nhours1')+1)).alias('density1'), (C('n3')/(C('weekly')+1)).alias('trend'),
        (C('n')/(C('nhours')+1)*C('ch_mean')).alias('hourlyclick'),(C('n')/(C('HistCTR_n_unique')+1)).alias('stable')])
    return z
