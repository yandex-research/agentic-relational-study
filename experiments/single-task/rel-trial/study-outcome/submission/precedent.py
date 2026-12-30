"""Similarity to previous studies that have posted analyses. This
complements the basic history features: keep new words (e.g. compound
names) and weight studies by closeness of their designs as well as text;
consider the strength of the evidence, not just the binary label."""
import numpy as np
from scipy.special import ndtri,ndtr
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from history import incidence


def hashed(x,anchor,ng=1):
    v=HashingVectorizer(n_features=2**22,ngram_range=(1,ng),lowercase=True,stop_words='english',
                        token_pattern=r'(?u)\b\w\w+\b',dtype=np.float32,alternate_sign=False,norm=None)
    t=v.transform(x)
    df=t[:anchor].getnnz(axis=0).astype(np.float32)
    wt=np.minimum(np.log((anchor+1)/(1+df)),8.5)
    wt[df>anchor*.32]=0
    t.data[:]=np.sqrt(t.data)*wt[t.indices]
    t.eliminate_zeros()
    return normalize(t)


def context(db,d,hist,block=384):
    # Use a fixed early sample for IDF, and feature hashing for later vocabulary.
    raw=hist.dropna(subset=['any']).sort_values('end')
    ids=raw.index
    cutoff=raw.end.values
    ref=hist.index[(hist.end<'2013-01-01') & hist['any'].notna()]
    # Text transforms (not target aggregates) need only be computed once.
    allids=ref.append(ids).append(d.index)
    a=db.st
    desc=a.brief_title.fillna('')+' '+a.official_title.fillna('')
    def tf(field,ng=1):
        x=hashed(field.reindex(allids).fillna(''),len(ref),ng)
        return x[len(ref)+len(ids):],x[len(ref):len(ref)+len(ids)].T.tocsr()
    tit=tf(desc)
    summ=tf(a.brief_summaries)
    crit=tf(db.el.criteria)
    detail=tf(a.detailed_descriptions)
    def entity(key):
        rel=getattr(db,key)
        return normalize(incidence(rel,d.index,key)),normalize(incidence(rel,ids,key)).T.tocsr()
    co=entity('condition');drug=entity('intervention')
    def both(z):return z.reindex(d.index).values,z.reindex(ids).values
    src=both(pd.Series(pd.factorize(a.source)[0],index=a.index))
    ind=both((a.source_class=='INDUSTRY').astype(int))
    ph=both(a.phase.fillna('other'))
    arm=both(a.number_of_arms.fillna(0))
    enroll=both(np.log(a.enrollment.fillna(0)+3).astype(np.float32))
    design=both(db.de.intervention_model.reindex(a.index).fillna(''))
    rand=both(db.de.allocation.reindex(a.index).eq('Randomized').astype(int))
    # Center outcomes at fixed domain baselines, to keep sparse evidence
    # contributions small. Include trials reporting secondary analyses only.
    yes=raw.y.notna().to_numpy()
    v=(raw.y.fillna(.63)-.63)
    f=raw.frac.fillna(.55)-.55
    logp=-np.log10(raw.pv.fillna(.014).clip(1.e-5,1))
    certainty=(.4*v+.18*f+.22*(raw.strong.fillna(.365)-.365)+.2*(.55-3.3*raw.pv.fillna(.167)).clip(-1.3,.55))
    secscore=(raw.sec_rate.fillna(.44)-.44)*.73+(raw.sec.fillna(.72)-.72)*.27
    score=certainty + .42*secscore
    targets=np.stack([score.values,certainty.values,secscore.values,v.values,f.values,logp.values-2,
             (np.log1p(raw.np.fillna(1))-1.0).values,(raw.strongfrac.fillna(.28)-.28).values,
             raw.nprimary.clip(upper=6).values-1.6,np.log1p(raw.nendpoints).values-1.75],axis=1).astype('float32')
    labs=['score','primary','sec','y','frac','logp','ntest','fstrong','npr','nend']
    # For analogous protocols use the p-value as evidence about the size
    # of the signal. Approximate a p-value as two-sided normal and discount
    # for the number of analyses; the correction is partial because these
    # tests within a trial are correlated.
    rawp=raw.pv.fillna(.055).values
    prev_m=raw.np.fillna(1).to_numpy().clip(1,20)
    adjp=1-(1-rawp)**(prev_m**.42)
    zscore=-ndtri(np.clip(adjp/2,1.e-6,.5))
    zscore=zscore.astype('float32')
    effn0=(a.enrollment.fillna(1.)+6)/a.number_of_arms.fillna(1).clip(1,6).where(db.de.intervention_model.reindex(a.index).eq('Parallel Assignment'),1)
    effn=both(np.log(effn0).astype('float32'))
    perr=np.log(prev_m).astype('float32')
    close_priors=np.stack([score.values,certainty.values,secscore.values,zscore,perr,v.values],axis=1).astype('float32')
    out=[]
    for i in range(0,len(d),block):
        valid_rows = min(block, len(d)-i)
        sl = np.arange(i, i+block).clip(max=len(d)-1)
        xx = {}
        def sim(pair):return (pair[0][sl]@pair[1]).toarray()
        def eq(pair):return pair[0][sl,None]==pair[1][None,:]
        ok=(d.timestamp.values[sl,None]>=cutoff[None,:])
        sp=eq(src);si=eq(ind);ps=eq(ph);arm2=eq(arm);sd=eq(design);sr=eq(rand)
        en=np.abs(enroll[0][sl,None]-enroll[1][None,:])
        ds=.17*ps+.1*arm2+.14*si+.1*sd+.05*sr+.24*np.exp(-.65*en)+.20*sp
        ds=ds.astype('float32')
        cs,dr=sim(co),sim(drug)
        ti,su,cr,de=sim(tit),sim(summ),sim(crit),sim(detail)
        words=.44*ti+.22*su+.22*cr+.12*de
        topic=.60*words+.25*cs+.15*dr
        best=.46*ti+.20*su+.18*cr+.07*de+.06*cs+.03*dr
        near=best+(.09*sp).astype('float32')
        rec=(d.timestamp.values[sl,None]-cutoff[None,:]).astype('timedelta64[D]').astype('float32')
        rec=np.exp(-np.maximum(rec,0)*(.00024))
        def pool(name,sim,reg,amount=4):
            sim=sim*ok
            cnt=sim.sum(axis=1)
            pred=(sim@targets[:,:amount])/(reg+cnt[:,None])
            for k,ar in zip(labs,pred.T):xx['pr_'+name+'_'+k]=ar
            xx['pr_'+name+'_cnt']=cnt
            mx=sim.max(axis=1)
            xx['pr_'+name+'_max']=mx
        pool('any',words**2.25,.25,10)
        pool('local',near**5,.013,10)
        pool('therapy',topic**3,.09,8)
        pool('ind',topic**2*si*rec,.22)
        pool('spon',words**1.8*sp,.12,8)
        pool('sponmed',(dr+.7*cs)*words*sp,.25)
        pool('related',topic**2.3*ds**3*rec,.025,10)
        pool('sd',best**2.6*ds**1.7,.065,8)
        pool('other',words**2.3*(~sp),.12)
        pool('cond',cs*ds**2.5*rec,.9)
        pool('elig',cr**3,.12)
        # Smooth maximum/closest clinical precedent, with a strength vs
        # ambiguity contrast between the best positive and negative matches.
        ss=near*(.65+.35*ds)
        mx=(ss*ok).max(axis=1)
        pool('best',np.exp((ss-mx[:,None])*33),.2,8)
        xx['pr_closest']=mx
        xx['pr_distance']=(ss*ok*(v.to_numpy()>0)).max(axis=1)-(ss*ok*(v.to_numpy()<0)).max(axis=1)
        xx['pr_distance2']=(ss*ok*(score.to_numpy()>.42)).max(axis=1)-(ss*ok*(score.to_numpy()<-.42)).max(axis=1)
        # A rough posterior-predictive power of an analogous comparison.
        # Do not let unrealistic extrapolations of sample size dominate.
        # N_eff is taken per arm for parallel designs, per study otherwise.
        # A skeptical normal effect prior shrinks z and contributes variance.
        valid=ok & yes
        coevent=.47*ti+.18*su+.16*cr+.06*de+.08*cs+.05*dr
        dissim=1.-(.25*ps+.25*arm2+.16*sr+.12*sd+.22*sp).astype('float32')
        pairok=coevent*(1.-.33*dissim)+.055*sp.astype('float32')
        tx=(effn[0][sl,None]-effn[1][None,:])
        pairnear=pairok*np.exp(-.095*np.abs(tx))
        rr=np.exp(np.clip(tx,-1.7,1.7))
        loc=.81*np.sqrt(rr)*zscore[None,:]
        spread=(1+.81*rr)**(-.5)
        power=ndtr((loc-1.96)*spread)+ndtr((-loc-1.96)*spread)
        pc=power-.48
        for k,r,w0 in [('trial',pairnear**6,.004),
                        ('pair',pairok**3,.09),('molecule',words**1.5*(.1+cs)*(.12+dr)*(.2+sp)*(.2+ps),.06)]:
            v1=valid*r.astype('float32')
            den=w0+v1.sum(axis=1)
            xp=lambda val: (v1*val).sum(axis=1)/den
            xx['pw_'+k+'_power']=xp(pc)
            xx['pw_'+k+'_mass']=den
            xx['pw_'+k+'_nratio']=xp(tx)
            ww=v1@close_priors/den[:,None]
            for k2 in range(6):xx['pw_'+k+'_'+str(k2)]=ww[:,k2]
        xx['pw_match']=(valid*pairnear).max(axis=1)
        out.append(pd.DataFrame(xx,index=d.index[sl]).iloc[:valid_rows])
    return pd.concat(out).astype('float32')
