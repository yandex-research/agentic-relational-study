"""Cross-fitted training features from text and linked historical outcomes.
All folds here are within the already observed historical labels. They are
part of model fitting (never used as validation or for model selection).
"""
from common import *
import gc
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

def ridge_scores(matrix,targets,fold):
    out=np.zeros(targets.shape,dtype=np.float32)
    observed=np.isfinite(targets)
    # multi-output regression with two observation masks (outcome, adverse)
    for mask,cols in [(observed[:,0],[0,1,2]),(observed[:,3],[3,4])]:
        for k in range(5):
            learn=mask & (fold!=k)
            pred=(fold==k)&(fold>=0)
            reg=Ridge(alpha=1.6,solver='lsqr',tol=.004,max_iter=36)
            reg.fit(matrix[learn],targets[learn][:,cols])
            out[np.ix_(pred,cols)]=reg.predict(matrix[pred])
        reg=Ridge(alpha=1.6,solver='lsqr',tol=.004,max_iter=36)
        reg.fit(matrix[mask],targets[mask][:,cols])
        out[np.ix_(fold<0,cols)]=reg.predict(matrix[fold<0])
    return out

def relational(mat,y,fold):
    # Empirical Bayes means on bipartite study-condition, study-site, etc.
    gm=np.nanmean(y,axis=0)
    mat.data[:]=1
    wt=(1./np.maximum(1,mat.sum(axis=1).A.ravel()))[:,None]
    result=np.empty((len(y),y.shape[1]+2),np.float32)
    for k in range(-1,5):
        use=(fold!=k)&(fold>=0)
        pred=(fold==k)
        agg=mat[use].T
        counts=agg@np.isfinite(y[use]).astype('f')
        sums=agg@np.nan_to_num(y[use])
        val=(sums+gm*3)/(counts+3)
        agg2=mat[pred]
        scores=np.column_stack([val,np.log1p(counts[:,[0,3]])])
        result[pred]=(agg2@scores)*wt[pred]
    result[np.asarray(mat.sum(1)).ravel()==0]=np.nan
    return result

def run(path):
    a=pl.read_parquet(path/'data.parquet')
    cols=['out','all','tests','lograte','rate']
    enrollment=np.maximum(1,np.nan_to_num(a['enrollment'].to_numpy()))
    adverse=a['adverse'].to_numpy()
    targets=np.column_stack([a['outcome'].cast(pl.Float32).to_numpy(),a['success'].cast(pl.Float32).to_numpy(),np.log(a['tests'].to_numpy()),
        np.log((adverse+.4)/(enrollment+4)).clip(-8,1),(adverse/enrollment).clip(0,1.8)**.6]).astype('f')
    known=np.any(np.isfinite(targets),axis=1)
    fold=np.random.default_rng(SEED+76).integers(0,5,len(a));fold[~known]=-1
    nct=a['nct_id'].to_numpy();assert np.array_equal(nct,np.arange(len(nct)))
    extra={}
    for name in ['sites','intervention','condition','sponsor']:
        rel=pl.read_parquet(path/(name+'.parquet')).drop_nulls()
        rows,values=rel.to_numpy().T
        m=sp.csr_matrix((np.ones(len(rows),'f'),(rows,values)),shape=(len(a),values.max()+1))
        score=relational(m,targets,fold)
        for i,col in enumerate(cols+['n','nad']):extra['te_'+name+'_'+col]=score[:,i]
    log('training encodings',known.sum())
    data=pl.read_parquet(path/'texts.parquet').sort('nct_id')
    assert np.array_equal(data['nct_id'].to_numpy(),nct)
    for name,fields,grams in [('title','brief_title official_title txtcondition txtintervention',2),('summary','brief_summaries baseline_population official_title',1),('criteria','criteria txtcondition',1),('source','source txtsponsors txtintervention txtcondition phase masking primary_purpose',2)]:
        text=data.select(pl.concat_str([pl.col(c).fill_null('').str.slice(0,2700) for c in fields.split()],separator=' ')).to_series()
        vect=TfidfVectorizer(min_df=5,ngram_range=(1,grams),max_features=100000,max_df=.9,sublinear_tf=True,dtype=np.float32,strip_accents=None)
        vect.fit(text.filter(pl.Series(known)).to_list())
        m=vect.transform(iter(text))
        log('tfidf',name,m.shape,m.nnz)
        score=ridge_scores(m,targets,fold)
        for i,col in enumerate(cols):extra['txt_'+name+'_'+col]=score[:,i]
        del m,text,vect
        gc.collect()
    pl.DataFrame(extra).write_parquet(path/'extra.parquet')
    log('done extra')

if __name__=='__main__':run(Path('/work/trial_val' if VAL else '/work/trial_fit'))
