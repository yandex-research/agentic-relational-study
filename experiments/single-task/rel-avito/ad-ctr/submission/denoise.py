"""Fit nuisance CTRs from observed training windows to reduce click sampling noise."""
import numpy as np
import pandas as pd
import catboost as cb
from scipy.stats import nbinom


def click_features(x, prefix):
    signals='n u h top kw zero ac loc days hm hsd hmax uniqh login same n_top n_q n_ac n_nonq n_low uq uc n_zt n_hq n_nz geo1 geo2 htrim hlog hgood hhi hlow htop hq hnq multi floc fh nperday'.split()
    title='cat n_cat price pr_rank n_first n_first2 n_title l_title latin upper digits'.split()
    v = x[[prefix+c for c in signals]].copy()
    v.columns=signals
    v['uncapped']=v.htrim*(1-v.hhi)+v.zero*.005
    return pd.concat([v,x[title]],axis=1)


def click_p(train,predict,k=4,seed=0):
    """Estimate P(click | type of ad, realized impressions) held out by ad.
    For training weights use realized impression info from the *label* interval.
    Also produce p from features of past four days as an ordinary CTR feature.
    """
    train=train.copy()
    predict=predict.copy()
    v=click_features(train,'y_')
    v4=click_features(train,'w4_')
    vp=click_features(predict,'w4_')
    probs=np.zeros(len(v)); phis=np.zeros(len(v)); phis_p=np.zeros(len(vp))
    ids=train.AdID.to_numpy()%k
    for i in range(k):
        fit=(ids!=i)&(train.y_obs.to_numpy()>0)
        idx=ids==i
        # Poisson regression of clicks per 100 impressions, offset via weights.
        model=cb.CatBoostRegressor(loss_function='Poisson',iterations=150,depth=5,
                                   learning_rate=.075,l2_leaf_reg=12,random_seed=seed+i,
                                   thread_count=9,allow_writing_files=False,verbose=False)
        n=train.loc[fit,'y_obs'].to_numpy()
        model.fit(v[fit],train.loc[fit,'y_click'].to_numpy()*100/n, sample_weight=n/n.mean())
        def get(a):
            return model.predict(a,prediction_type='Exponent',thread_count=6)/100
        probs[idx]=get(v[idx]);phis[idx]=get(v4[idx]);phis_p+=get(vp)/k
    train['y_hat']=probs.clip(.0003,.08)
    train['ph']=np.where(train.w4_n>0,phis,np.nan)
    predict['ph']=np.where(predict.w4_n>0,phis_p,np.nan)
    return train,predict


def soft(x):
    """Weight an observed impression count by estimated probability of >=1 click.
    Target E[log(clicks/n) | clicks>0] under a mildly overdispersed count model.
    """
    mu=x.y_obs.to_numpy()*x.y_hat.to_numpy()
    grid=np.geomspace(.0001,200,600)
    shape=5
    mat=nbinom.pmf(np.arange(1,801),shape,(1/(1+grid/shape))[:,None])
    pw=mat.sum(axis=1)
    lv=(mat @ np.log(np.arange(1,801)))/pw
    val=np.exp(np.interp(mu,grid,lv))/x.y_n.to_numpy()
    w=np.interp(mu,grid,pw,left=0)
    return np.minimum(1.,val),w
