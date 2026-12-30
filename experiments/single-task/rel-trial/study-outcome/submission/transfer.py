"""Transfer historical p-value distributions by kernel ridge regression.

Unlike target encoding a single category, these regressions account for
correlations between the neighbors as well as their similarity to the
study. Use fixed variance ratios for linear and interaction kernels. Make
training features out of time, reconditioning at each prediction origin.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer
from history import incidence
from kernel import gram,gpu


def word_kernel(text,ref,n,kind='unigram'):
    kw={'token_pattern':r'(?u)\b\w\w+\b'}
    if kind=='bigram':kw['ngram_range']=(1,2)
    if kind=='char':kw=dict(analyzer='char_wb',ngram_range=(4,4))
    v=HashingVectorizer(n_features=2**21,dtype=np.float32,alternate_sign=False,norm=None,**kw)
    x=v.transform(text)
    # Vocabulary-free representation, IDF anchored to early trial history.
    df=x[ref].getnnz(axis=0).astype(np.float32)
    w=np.minimum(np.log((ref.sum()+1.)/(df+1.))+.5,8)
    x.data[:]=(np.log(x.data)+1)*w[x.indices]
    # words seen only in the same example contribute only to diagonal;
    # retain them for diagonal normalization (ridge)
    return gram(normalize(x),n)


def kernels(db,d,x,ref,n):
    ids=d.index
    cond=gram(normalize(incidence(db.condition,ids,'condition')),n)
    inv=gram(normalize(incidence(db.intervention,ids,'intervention')),n)
    fac=gram(normalize(incidence(db.facility,ids,'facility')),n)
    spo=gram(normalize(incidence(db.sponsor,ids,'sponsor')),n)
    ti=d.brief_title.fillna('')+' '+d.official_title.fillna('')
    title=word_kernel(ti,ref,n,'bigram')
    ch=word_kernel(ti,ref,n,'char')
    sm=word_kernel(d.brief_summaries.fillna(''),ref,n)
    cr=word_kernel(d.criteria.fillna(''),ref,n)
    detail=word_kernel(d.detailed_descriptions.fillna(''),ref,n)
    base=word_kernel(d.baseline_population.fillna(''),ref,n,'bigram')
    near=.34*title+.11*ch+.17*sm+.15*cr+.1*cond+.08*inv+.05*detail
    content=.09*title+.04*ch+.04*sm+.045*cr+.035*detail+.02*base+.055*fac+.038*cond+.02*inv+.016*spo
    related=.51*near*spo+.30*near.pow(3)+.10*near*(cond+inv)
    ind=gpu(x.industry.values[:,None]); ib=(2*ind-1);same=(gram(ib,n)+1)/2
    def k(cols,rank=False,rbf=None):
        u=x[cols.split()].to_numpy(dtype=np.float32)
        if rank:
            vals=np.stack([np.searchsorted(np.sort(a),b,side='left')+np.searchsorted(np.sort(a),b,side='right') for a,b in zip(u[ref].T,u.T)],axis=1)
            u=vals.astype(np.float32)/(2*ref.sum())
        u=(u-u[ref].mean(axis=0))/(u[ref].std(axis=0)+.16)
        z=gram(u,n)/u.shape[1]
        if rbf is None:return z
        ss=gpu(np.mean(u**2,axis=1))
        return (-rbf*(ss[:,None]+ss[None,:n]-2*z).clip(min=0)).exp()
    study='industry phase phase3 phase2 phase4 nophase observational arms arm1 arm2 single cross parallel mask randomized age enrollment sites en_site en_arm en_age en_site_age'
    stratum=k(study,rank=True,rbf=1.)
    broad=k('i_ca i_neurodeg i_mental i_surg i_solid i_lipid i_heart i_pain i_acute i_eye i_resp i_diabetes i_weight i_heme i_skin i_mort i_device i_image i_mech i_objective i_obg i_behave i_addict i_service i_neuro t_placebo t_addin t_single t_compare t_active t_ni t_severe t_pilot t_mild c_pain c_psych brand measurable validated_target matched surro efficacious')
    style=k('maxage minage healthy female federal anyNIH has_dmc len_brief_title len_official_title len_criteria len_detailed_descriptions len_baseline_population len_brief_summaries nintervention ncondition pr_us n_country src_nbefore pr_anon',rank=True,rbf=1.5)
    prior=k('composite study_prior indication_prior pharm_prior academic_prior',rank=True)
    core=k(study,rank=True)
    mix=content+related
    struct=.055*stratum+.055*core+.063*core*same+.10*style+.06*broad*(stratum+.5*same)+.14*prior
    # localized text, broader text similarity, or both with clinical structure
    return {'topic':content*1.7+.25*related+.032*same+.07*broad,
            'family':mix+.04*same,
            'rich':.85*mix+struct+.025*same}


def transfer(db, d, x, labels, hist, block=2048):
    """Use only historical training rows as support. Evaluate kernel
    products with a fixed set of column keys; queries are only on the
    left side. Padding is to keep numerical kernel shapes fixed as well.
    """
    tr = labels[labels.outcome.notna()].copy()
    tr['known'] = hist.end.reindex(tr.index)
    tr = tr.sort_values(['known','nct_id'])
    n = len(tr)
    assert (tr.known > tr.timestamp).all()
    res = hist.loc[tr.index]
    assert np.array_equal(res.y.values, tr.outcome.values)
    tg = pd.DataFrame({'y':res.y, 'pv':res.pv, 'frac':res.frac,
                       'strong':res.strong, 'sec':res.sec.fillna(.72),
                       'secfrac':res.sec_rate.fillna(.45),
                       'logp':-np.log10(res.pv.clip(.00001,1)),
                       'mult':np.log1p(res.np)})
    tg['soft'] = .46*tg.y + .15*tg.strong + .15*tg.frac + .24*tg.secfrac
    prior = np.array([.64,.15,.54,.39,.72,.44,2.,1.,.55], dtype=np.float32)
    M = gpu(tg.values.astype('float32')-prior)
    ref = np.zeros(n + block, dtype=bool)
    ref[:n] = tr.known < pd.Timestamp('2013-01-01')
    queries = labels.index[labels.outcome.isna()]
    batches = []
    for i in range(0, max(1, len(queries)), block):
        q = queries[i:i+block]
        # Fill unused rows with an arbitrary fixed history record. They are
        # not part of any reference set and their outputs are discarded.
        keys = tr.index.append(q)
        idx = keys.append(tr.index[:1].repeat(block-len(q)))
        tt = labels.timestamp.reindex(idx)
        kn = np.searchsorted(tr.known.values, tt.values, side='right')
        out = {}
        mats = kernels(db, d.reindex(idx), x.reindex(idx), ref, n)
        for tag, K in mats.items():
            ridge = {'topic':1.45,'family':.95,'rich':1.1}[tag]
            K.add_(.05)
            K.diagonal().add_(ridge)
            # Condition only on labels known by the row's timestamp.
            # A leading m x m block of the Cholesky factor is the factor
            # for the first m studies. The first m entries of the triangular
            # solves below depend only on that block and the first m entries
            # of the right-hand sides. Zero out later entries before doing
            # the dot product, giving K[i,:m] (K_m + ridge I)^-1 y[:m].
            L = torch.linalg.cholesky(K[:n])
            tmp = torch.linalg.solve_triangular(L, M, upper=False)
            Z = torch.linalg.solve_triangular(L, K.T, upper=False).T
            ok = torch.arange(n,device='cuda')[None,:] < torch.as_tensor(kn,device='cuda')[:,None]
            Z.masked_fill_(~ok, 0.)
            P = Z @ tmp
            a = P[:len(keys)].cpu().numpy() + prior
            for k, r in zip(tg.columns, a.T):
                out['gp_'+tag+'_'+k] = r
            out['gp_'+tag+'_info'] = Z[:len(keys)].square().sum(1).cpu().numpy()
            del L, Z, P
        del mats, K
        df = pd.DataFrame(out, index=keys)
        batches.append(df if i == 0 else df.iloc[n:])
    return pd.concat(batches).reindex(d.index)
