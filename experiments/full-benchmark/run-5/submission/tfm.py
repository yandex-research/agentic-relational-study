"""Local tabular foundation models. Each fits on the historical context only."""
from common import *
import gc


def pfn(x, y, z, reg=False, n=4, seed=0, mode='median', cache=False):
    # No transductive preprocessing or fitting on inference rows: at
    # inference each row attends to the training context.
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    cls = TabPFNRegressor if reg else TabPFNClassifier
    torch.set_num_threads(4)
    opts = dict(
        n_estimators=n,
        model_path='/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors',
        device='cuda', random_state=SEED + seed, ignore_pretraining_limits=True,
        fit_mode='fit_with_cache' if cache else 'fit_preprocessors',
    )
    m = cls(**opts)
    m.fit(to_np(x), np.asarray(y))

    def predict(v):
        return m.predict(v, output_type=mode) if reg else m.predict_proba(v)[:, 1]

    if cache:
        Z = to_np(z)
        out = np.concatenate([predict(Z[i:i + 4096]) for i in range(0, len(Z), 4096)])
    else:
        out = predict(to_np(z))
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return out


def filter_features(x, y, k, reg=False):
    import catboost as cb
    params = dict(iterations=200, depth=5, learning_rate=.087, thread_count=8,
                  allow_writing_files=False, random_seed=SEED, verbose=False)
    m = (cb.CatBoostRegressor if reg else cb.CatBoostClassifier)(**params).fit(to_np(x), y)
    return x.columns[np.argsort(-m.feature_importances_)[:k]]


def kumo(x, y, z, reg=False, n=4, seed=0):
    """Use the offline Hub cache and K/V cache. All columns are numeric,
    i.e., no category detection needs to happen on the prediction side."""
    import torch, sdm
    torch.manual_seed(seed + SEED)
    torch.set_num_threads(4)

    def table(frame):
        df = pd.DataFrame(to_np(frame), columns=['f' + str(i) for i in range(frame.shape[1])])
        return sdm.TableTensor.from_pandas(
            df=df, stypes={c: 'numerical' for c in df.columns}, device='cuda',
        )

    m = sdm.models.KumoTabular(task='regression' if reg else 'classification',
                               device='cuda', size='large')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        target = pd.DataFrame({'y': np.asarray(y, dtype='float32' if reg else 'int64')})
        yt = sdm.TableTensor.from_pandas(
            df=target, stypes={'y': 'numerical' if reg else 'categorical'}, device='cuda',
        )
        m.fit(x=table(x), y=yt, num_estimators=n, estimator_batch_size=1)
        out = []
        for i in range(0, len(z), 4096):
            r = m.predict(table(z[i:i + 4096]))
            p = r.to_pandas()
            # The categorical decoder may return columns in either order.
            # Select by the positive class label, not a column position.
            col = 'q500' if reg else next(c for c in p.columns if str(c) == '1')
            out.append(p[col].to_numpy().copy())
        m.clear()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(out)
