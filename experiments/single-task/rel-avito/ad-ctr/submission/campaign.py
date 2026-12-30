"""Catalogue/feed style and launch volume estimates."""
import os
os.environ.setdefault('POLARS_MAX_THREADS','9')
import pandas as pd
import numpy as np
import re
from scipy.sparse import hstack,csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from data import load_ads
from titles import clean


def shape(s):
    s=re.sub('[а-яё]+','r',s)
    s=re.sub('[А-ЯЁ]+','R',s)
    s=re.sub('[0-9]+','0',s)
    s=re.sub('[a-z]+','a',s)
    s=re.sub('[A-Z]+','A',s)
    return ' '+s+' '


def style_graph(ads):
    title=ads.Title.fillna('');cat=ads.CategoryID.fillna(-1)
    t=title.map(clean)
    sh=title.map(shape)
    price=ads.Price.fillna(0)
    logp=np.log(price.to_numpy()+10)
    def freq(x):return x.map(x.value_counts())
    first=t.str.split().str[0].fillna('')
    end=t.str.split().str[-1].fillna('')
    def ncat(x):return x.groupby([cat,x]).transform('size')
    style=sh.str.split().str[:2].str.join(' ')
    exact=title.str.len()
    tag=np.select([price<=1,price%1000==0,price%100==0,price%100==99,price%100==90,price%10==0,price%1!=0,price%10==9],[1,2,3,4,5,6,7,8],default=9)
    pf=pd.DataFrame(dict(s_price=ncat(price),s_prtag=tag,s_form=freq(sh),s_last=ncat(end),s_form2=ncat(style),
              s_prform=ncat(style+pd.Series(tag,index=ads.index).astype(str)),s_cap=title.str.count('[А-ЯЁ]'),
              s_punc=title.str.count('[!?,.]'),s_slash=title.str.count('/'),s_minus=title.str.count('-'),
              s_trunc=exact>=49,s_numend=title.str.endswith(tuple('0123456789')),
              s_ndig=title.str.count('[0-9]+'),s_nalpha=title.str.count('[A-Za-z]+'),s_first=first.str.len(),
              s_x=sh.str.count('A'),s_ls=sh.str.len(),s_sumalph=title.str.count('[a-z]')),
              index=ads.index,dtype='float32')
    def vec(txt,k1,k2,mode):
        return TfidfVectorizer(analyzer=mode,ngram_range=(k1,k2),min_df=2,
                 sublinear_tf=True,dtype=np.float32).fit_transform(txt)
    text=vec(t,3,5,'char_wb')
    pre=vec(t.str.slice(0,14),3,5,'char')
    styl=vec(sh,3,7,'char')
    cap=vec(t.str.replace(r'[0-9]+','0',regex=True),1,2,'word')
    mat=normalize(hstack([text*.82,pre*.68,styl,cap*.68],format='csr'))
    exact=exact.to_numpy();pv=price.to_numpy(); k=26
    idx=np.zeros((len(ads),k),'int32');w=np.zeros_like(idx,dtype='float32')
    for inds in cat.groupby(cat).indices.values():
        for i in range(0,len(inds),512):
            ii=inds[i:i+512]
            base=(mat[ii]@mat[inds].T).toarray()
            dist=np.abs(logp[ii,None]-logp[None,inds])
            sim=base*.71+.10*np.exp(-dist)+.05*(pv[ii,None]==pv[None,inds])+.10*(tag[ii,None]==tag[None,inds])+.04*(exact[ii,None]==exact[None,inds])
            sim[np.arange(len(ii)),np.arange(i,i+len(ii))]=-1
            n=min(k,len(inds)-1)
            ids=np.argsort(-sim,axis=1)[:,:n]
            idx[ii,:n]=inds[ids]; w[ii,:n]=np.take_along_axis(sim,ids,axis=1)
    pf['s_sim']=w[:,0];pf['s_sim5']=w[:,:5].mean(1);pf['s_sim20']=w[:,:20].mean(1)
    weights=w**3
    weights/=weights.sum(1,keepdims=True)
    pf['s_dist']=(weights*np.abs(logp[idx]-logp[:,None])).sum(1)
    pf['s_tag']=(weights*(tag[idx]==tag[:,None])).sum(1)
    pf['s_eff']=1/(weights**2).sum(1)
    graph=csr_matrix((weights.ravel(),idx.ravel(),np.arange(0,idx.size+1,k)),shape=(len(ads),len(ads)))
    return pf,graph


def campaign(df,ads=None):
    if ads is None:ads=load_ads()
    pf,graph=style_graph(ads)
    out=[]
    start=np.zeros(len(ads));peak=np.zeros(len(ads));init=np.zeros(len(ads))
    for d,frame in df.groupby('day',sort=True):
        a=frame.set_index('AdID').reindex(ads.index)
        n=a.n.values; n4=a.n4.values
        seen=(n>0);age=a.age.values
        peak=np.maximum(peak,np.maximum(a.n4max.fillna(0).to_numpy(),a.n8max.fillna(0).to_numpy()))
        start=np.where(seen&(start==0),n,start)
        init=np.where(age<=3,n,init)
        init=np.where((init==0)&seen,n4,init)
        # Estimate rate at launch from up to first three days, when available
        rl=init*4/np.minimum(3,np.maximum(.5,np.nan_to_num(age)+.65))
        rl=np.where(seen,rl,0)
        rate=a.rateblend.fillna(0).to_numpy()
        weight=1-np.exp(-rl*.008)
        logy=np.log(1/(rl+1.5)+.0045)
        w1=1-np.exp(-rate*.008)
        src=pd.DataFrame(dict(seen=seen,low=(rate<6)&seen,active=n4>0,large=rate>50,win=(rl>50),
              new=(age<4),newbig=(age<4)&(rate>50),
              nl=np.log1p(rl),sl=np.log1p(start),rl=np.log1p(rate),peak=np.log1p(peak),
              wn=weight,wl=weight*logy,wp=w1, ll=w1*np.log(1/(rate+1.5)+.0045),
              kw=a.kw,ac=a.ac,h=a.htrim,top=a.top,logi=a.login,hz=a.zero,
              cold=(age>3)&(age<12)&(n<12), burst=(peak>20)&(rate<10),
              repeat=a.multi.clip(1,5), geo=a.geo1+a.geo2,loc=a.floc),index=ads.index).fillna(0).astype('float32')
        v=pd.DataFrame(graph @ src.to_numpy(),index=ads.index,columns=src.columns)
        for k in ['nl','sl','rl','peak','kw','ac','h','top','logi','hz','geo','loc','repeat']:
            v[k]=v[k]/v.seen.clip(.001)
        v['ini']=(v.wl-.02*3.5)/(v.wn+.02)
        v['now']=(v.ll-.02*3.5)/(v.wp+.02)
        v['speed']=np.log(1+rl)-v.nl
        v['change']=v.rl-v.nl
        v['prate']=np.log1p(rl)
        v['gap']=np.log1p(rl)-np.log1p(rate)
        v['start']=np.log1p(start)
        dd=pd.concat([pf,v.add_prefix('launch_')],axis=1)
        dd['day']=d
        out.append(dd)
    return pd.concat(out).reset_index()

