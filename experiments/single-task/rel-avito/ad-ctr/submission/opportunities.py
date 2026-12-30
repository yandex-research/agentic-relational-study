"""Additional context about the searches, positions and types of traffic each listing gets."""
import os
os.environ.setdefault('POLARS_MAX_THREADS','9')
import pandas as pd
import polars as pl


def extra(s,d):
    p=pl.col
    sub=s.filter(p('t')<=d)
    t=p('t')
    frac=t-t.floor()
    days=p('d')
    h=p('h')
    # Known histCTR values shared among a large number of different ads are
    # likely fallback values, rather than applicable rates for an individual ad.
    sub=sub.with_columns(
        hcount=p('AdID').n_unique().over('h'),
        dn=pl.len().over('d','AdID'),
        uid=pl.len().over('UserID','d','AdID'),
        repeat=pl.len().over('UserID','AdID'),
        usern=pl.len().over('UserID','d'),
        user_all=pl.len().over('UserID'),
        s_count=p('UserID').n_unique().over('q'),
        loc_count=pl.len().over('lid'),
        citydens=pl.len().over('lid','AdID'),
        localn=pl.len().over('cid','lid'),
        pop=pl.len().over('cid'),
        nq=pl.len().over('q','AdID'),
        in_h=pl.len().over('AdID','h'),
        est=((.15*p('UserID').n_unique().over('AdID')+.85*pl.len().over('AdID'))/(d-t.min().over('AdID')+.6)).log1p()
    )
    # Companion ad on the same results page
    search=sub.select('SearchID','AdID','top', 'h','est','acat')
    sub=sub.join(search.with_columns(top=~p('top')),on=['SearchID','top'],how='left',suffix='_peer')
    kw=p('kw')
    dd=pl.len()
    top=p('top')
    recent=t>d-3
    z=p('zero')
    nh=(h>.00002)&(p('hcount')<250)
    qfreq=(p('s_count')/d)
    cap=p('uid')
    acount=p('repeat')
    adjctr=h.clip(.0003,.035)
    agg=dict(
        cap1=(cap==1).mean(),cap2=(cap==2).mean(),cap3=(cap>=3).mean(),
        cap3last=(cap>=3).filter(recent).mean(), cap_q=(cap>=3).filter(kw).mean(),
        cap_per=(1/cap).mean(),cap1n=(cap==1).sum(),cap3n=(cap>=3).sum(),
        repeats=(acount>cap).mean(),maxrepeat=acount.max(),
        ushare=(acount/dd).mean(),herf=(1/acount).mean()*acount.mean(),
        user_busy=(p('usern').log()).mean(),all_busy=(p('user_all')/d).log1p().mean(),
        user_few=(p('usern')<=5).mean(),user_heavy=(p('usern')>=40).mean(),
        hpop=(p('hcount')/d).log1p().mean(),huniq=(p('hcount')<5).mean(),
        hvery=(p('hcount')>300).mean(),hgood=nh.mean(),hreal=adjctr.filter(nh).mean(),
        hsame=(p('in_h')/dd).mean(),hdom=p('in_h').max()/dd,
        hrep=(h.filter(~z).n_unique()/dd),
        hday=(p('in_h')/p('dn')).log().mean(),
        h1click=((1/h-(1/h).round()).abs()<.5e-6/h**2).filter(h>.00004).mean(),
        hist_tail=(h>.03).filter(~kw).mean(),
        hnear=adjctr.filter(recent&nh).mean(),
        match=p('q').str.len_chars().filter(kw).mean(),
        keyrate=qfreq.log1p().filter(kw).mean(),rarekey=(qfreq<.7).mean(),
        sharekey=(p('nq')/p('s_count')).filter(kw).mean(),
        k3=(p('nq')>=3).filter(kw).mean(),
        qdom=p('nq').filter(kw).max()/dd,
        locpop=(p('loc_count')/d).log1p().mean(),locmax=p('citydens').max()/dd,
        locshare=(p('citydens')/dd).mean(),
        locmin=(p('loc_count')/d).min(),
        pop=(p('pop')/d).log1p().mean(),local=(p('localn')/d).log1p().mean(),
        popmin=(p('localn')/d).min(),
        peerpos=p('AdID_peer').is_not_null().mean(),peer_count=p('AdID_peer').n_unique(),
        peer_same=(p('acat_peer')==p('acat')).mean(),
        peerzero=(p('h_peer')<=1.01e-5).mean(),
        peerh=p('h_peer').clip(.0003,.03).mean(),
        peerlog=p('est_peer').mean(), peerstd=p('est_peer').std(),
        peermin=p('est_peer').min(),peerqw=p('est_peer').filter(kw).mean(),
        frac_sin=(frac*6.283).sin().mean(),frac_cos=(frac*6.283).cos().mean(),
        weekend=((days%7)<=1).mean(), evening=(frac>.7).mean(),early=(frac<.45).mean(),
        t_min=frac.min(),t_max=frac.max(),onset=frac.first(),
        last_1h=(t>d-1/24).sum(),last_4h=(t>d-1/6).sum(),last_8h=(t>d-1/3).sum(),
        top3d=top.filter(recent).mean(),pos7q=(~top & kw).mean(),
        low_zero=((~top)&z).mean(),top_nonkw=(top&(~kw)).mean(),
        top1c=(top & (cap==1)).mean(),top3c=(top & (cap>=3)).mean(),
        ac3=(p('allcat') & top).mean(), useract=((cap>=3)&(~kw)&top).mean(),
        # Exposure rates just before the forecast and gaps between distinct user arrivals
        recentu=p('UserID').filter(recent).n_unique(),
        gaplast=d-t.tail(10).min(), pres1=d-t.tail(2).min(),pres5=d-t.tail(5).min(),
        gap3=d-t.tail(3).min(), gap20=d-t.tail(20).min(),
        average_gap=t.diff().filter(t.diff()>.001).mean(),
        last_h=adjctr.tail(10).mean(),last_pos=top.tail(10).mean(),
        last_kw=kw.tail(10).mean(),last_zero=z.tail(10).mean()
    )
    return sub.sort('AdID','t','SearchID').group_by('AdID').agg(**agg).to_pandas().set_index('AdID').add_prefix('op_')


def extra_features(ads,events,end):
    import time
    feats=[]
    for d in list(range(1,end-3))+[end]:
        st=time.perf_counter()
        xx=extra(events,d).reindex(ads.index)
        xx['day']=d
        feats.append(xx.astype('float32'))
        print('opportunity',d,round(time.perf_counter()-st,2),flush=True)
    return pd.concat(feats).reset_index()

