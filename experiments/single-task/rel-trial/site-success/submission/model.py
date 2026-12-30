"""CatBoost components. Reporting hazard and conditional probability of
qualifying are estimated on distinct risk sets. See history.snapshot."""
import pandas as pd
import numpy as np
import catboost as cb


def assemble(z,h):
    ix = h.index
    return pd.concat([z.loc[ix],h.drop(columns=['event','for_event','y','reporting'],errors='ignore')],axis=1).astype('float32')


def fit_success(x, y, test, depth=5, it=200, reg=4, lr=.064, weight=.2, seed=0, verbose=False):
    model = cb.CatBoostClassifier(loss_function='Logloss', iterations=it, depth=depth, learning_rate=lr,
                l2_leaf_reg=reg, border_count=64, random_seed=seed, thread_count=8,
                allow_writing_files=False, verbose=verbose)
    w = np.power(np.clip(x.nfac.to_numpy(),2,125), weight)
    model.fit(x, y, sample_weight=w/w.mean())
    pred = model.predict_proba(test)[:,1]
    return pred,model


def hazard_factors(z, h, te, seed=0, verbose=False):
    """Two transitions: availability of results and an eligible analysis."""
    use = h[(h.for_event==1)&(h.year>=2010)]
    tr = assemble(z, use)
    cb1 = cb.CatBoostClassifier(loss_function='Logloss', iterations=550, depth=6, learning_rate=.080,
                l2_leaf_reg=3.0, border_count=96, random_seed=seed, thread_count=10,
                allow_writing_files=False, verbose=verbose)
    wt = ((tr.nfac.clip(1,80).to_numpy())**.12) * np.power(.95,tr.year.max()-tr.year.to_numpy())
    cb1.fit(tr, use.reporting, sample_weight=wt/wt.mean())
    report = cb1.predict_proba(te)[:,1]
    use = h[h.reporting==1]
    tr = assemble(z,use)
    cb2 = cb.CatBoostClassifier(loss_function='Logloss', iterations=410, depth=5, learning_rate=.081,
                l2_leaf_reg=3.0, border_count=96, random_seed=seed+71, thread_count=10,
                allow_writing_files=False, verbose=verbose)
    cb2.fit(tr, use.event)
    primary = cb2.predict_proba(te)[:,1]
    return report, primary
