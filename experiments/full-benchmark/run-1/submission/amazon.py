"""Forecast review incidence and value, separating price and volume."""
from amazon_features import *
import shutil
from dense import train as fit_dense
from scipy.special import expit, logit


def assemble(task, stamps, files):
    user = task.startswith('user')
    key = UID if user else PID
    paths = [fs[0 if user else 1] for fs in files]
    cols = [c for c in pl.read_parquet_schema(paths[0]) if c != 'Id']
    df = B.train(task)
    if user:
        df = df.merge(B.train('user-ltv'), on=[key, 'timestamp'], how='inner')
    df = df[df.timestamp.isin(stamps[:-1])].sort_values(['timestamp', key]).reset_index(drop=True)
    x = np.empty((len(df), len(cols)), np.float32)
    k = 0
    for i, (p, t) in enumerate(zip(paths, stamps)):
        feat = pl.read_parquet(p)
        idx = pd.Index(feat['Id'].to_numpy())
        mat = feat.select(cols).to_numpy(order='c')
        del feat
        if t == stamps[-1]:
            z = mat
        else:
            ids = df.loc[df.timestamp == t, key].to_numpy(dtype='int64')
            at = idx.get_indexer(ids)
            assert (at >= 0).all()
            x[k:k + len(ids)] = mat[at]
            k += len(ids)
        del mat
    assert k == len(x)
    weight = np.asarray(.9**(((B.cut - df.timestamp).dt.days.to_numpy() - 91) / 91), np.float32)
    log('assembled', task, x.shape, z.shape)
    return x, df, z, idx, weight, cols


def for_task(task, idx, p):
    key = UID if task.startswith('user') else PID
    return pd.Series(p, index=idx).reindex(B.query(task)[key]).fillna(.7 if 'churn' in task else 0.).to_numpy()


def classifier(task, idx, x, y, z, w, cols):

    def monitor(name, p):
        if VALID:
            pred = for_task(task, idx, p)
            log(task, name, round(score(pred, B.val(task)), 7), pred.mean())
    configs = [dict(it=254 if task == 'user-churn' else 394, max_depth=7, learning_rate=.072),
        dict(it=344 if task == 'user-churn' else 486, max_depth=6, learning_rate=.064, colsample_bytree=.54),
        dict(it=245 if task == 'user-churn' else 364, max_depth=8, learning_rate=.06, min_child_weight=36,
        colsample_bytree=.53)]
    preds = xgb_models(x, y, z, configs, w, curve=monitor, bins=128, imp=20, cols=cols)
    pred = np.mean(preds, axis=0)
    monitor('mean', pred)
    normal = fit_dense(x, y, z, w, kind='normal', repeat=2, epochs=8)
    if task == 'user-churn':
        return .76 * pred + .24 * normal
    rank = fit_dense(x, y, z, w, kind='rank', repeat=2, epochs=9)
    return .50 * pred + .15 * normal + .35 * rank


def item_scale(x, c):
    rate = lambda k: x[:, c.index(k)].clip(0)
    base = .36 * rate('e32') * 91 / 32 + .32 * rate('e100') * .91 + .16 * rate('e360') * .253 + .16 * rate('n91')
    return 1 + .93 * base


def item_ltv(idx, x, y, z, wt, c):
    task = 'item-ltv'
    price = z[:, c.index('price')].astype('float64').round(2)
    value = x[:, c.index('price')].clip(.01)
    # The label in units of the stored catalogue price is a count.
    count = (y / value).round().clip(0)
    base = item_scale(x, c)
    future = item_scale(z, c)
    if VALID:
        lab = B.val(task)

    def convert(p):
        return np.round(p.clip(0)) * price

    def monitor(name, p):
        if VALID:
            pred = for_task(task, idx, convert(p))
            log(task, name, round(score(pred, lab, False), 6), pred.mean())
    monitor('scale', future)

    def fit(b, fs, weight, configs):
        v = np.log((count + .5) / b)
        def inv(p):
            return (np.exp(p) * fs - .5).clip(0)
        models = xgb_models(x, v, z, configs, weight, bins=96, curve=lambda name, p: monitor(name, inv(p)),
            imp=12, cols=c)
        return [inv(p) for p in models]
    # Centering the target around a time-series forecast makes the high
    # volume tail easier to learn from. Upweight valuable and popular books.
    params = dict(objective='reg:absoluteerror', it=340, learning_rate=.065, max_depth=7, reg_lambda=2,
        min_child_weight=15, colsample_bytree=.6)
    ps = fit(base + .5, future + .5, wt * np.sqrt((value / 15).clip(.1, 10)) * base.clip(1, 600)**.56,
        [params, dict(params, max_depth=6, it=360, learning_rate=.06)])
    ps += fit(np.ones_like(base), np.ones_like(future), wt * base.clip(1, 500)**.32,
        [dict(params, max_depth=7, it=282)])
    tree = ps[0] * .29 + ps[1] * .29 + ps[2] * .42
    # Smooth estimators can extrapolate better at the top end of the market.
    neural = []
    v = np.log((count + .35) / (base + .35))
    w = wt * np.sqrt((value / 15).clip(.1, 10)) * base.clip(1, 600)**.53
    for j, k in enumerate(['rank', 'normal', 'normal', 'normal']):
        if j == 2:
            # Avoid anchoring the long-tailed regression on a single recent
            # quarter. Force two members to be date-independent.
            timecols = [i for i, f in enumerate(c) if f.startswith('date_')]
            x[:, timecols] = 0
            z[:, timecols] = 0
        p = fit_dense(x, v, z, w, kind=k, objective='mae', epochs=11, rs=j)
        neural.append((np.exp(p.clip(-5, 5)) * (future + .35) - .35).clip(0))
    nn = np.mean(neural, axis=0)
    monitor('mlp', nn)
    # The expanding-window fits tend to overshoot mature titles during
    # deceleration. Use a mild correction estimated on rolling quarters.
    recent = z[:, c.index('first')] < 15
    pred = .48 * tree * np.where(recent, 1., .865) + .52 * nn * np.where(recent, 1., .925)
    return convert(pred)


def user_scale(x, c):
    rate = lambda k: x[:, c.index(k)].clip(0)
    past = rate('all_price').clip(4, 120)
    return .60 * past + .38 * rate('ewspend63') * 91 / 63 + .23 * rate('spend91') + .11 * rate('ewspend180') * .505 + .16 * rate('ewspend360') * .253


def user_ltv(idx, x, y, z, wt, c, p_churn):
    task = 'user-ltv'
    if VALID:
        lab = B.val(task)

    def monitor(name, p):
        if VALID:
            pred = for_task(task, idx, p.clip(0))
            log(task, name, round(score(pred, lab, False), 7), pred.mean())
    b = user_scale(x, c)
    bz = user_scale(z, c)
    # Model spend quantiles conditional on activity, then account for the
    # point mass at zero when decoding the unconditional median.
    use = y > 0
    levels = [.04, .13, .23, .33, .41, .47, .50]
    vs = xgb_models(x[use], np.log(y[use] / b[use]), z,
        [dict(objective='reg:quantileerror', quantile_alpha=levels, it=220, max_depth=6, learning_rate=.08,
        min_child_weight=24, reg_lambda=2, colsample_bytree=.62)], wt[use] * (b[use].clip(10, 800) / 30)**.45,
        bins=96)[0]
    net = fit_dense(x[use], np.log(y[use] / b[use]), z, wt[use] * (b[use].clip(10, 800) / 30)**.45,
        kind='normal', objective='quantile', quantiles=levels, repeat=3, epochs=12)
    val = (.34 * np.exp(np.sort(vs, axis=1)) + .66 * np.exp(np.sort(net, axis=1))) * bz[:, None]

    def combine(bias=0):
        pr = expit(logit(p_churn.clip(.00001, .99999)) + bias)
        alpha = 1 - .5 / (1 - pr)
        ans = np.zeros_like(alpha)
        ans[alpha > 0] = val[alpha > 0, 0]
        for j, (lo, hi) in enumerate(zip(levels, levels[1:])):
            ans += (val[:, j + 1] - val[:, j]) * np.clip((alpha - lo) / (hi - lo), 0, 1)
        return ans
    for bias in [-.05, 0, .06, .12, .17, .22, .28, .35, .42, .5]:
        monitor('q ' + str(bias), combine(bias))
    return combine(.135)


def main():
    stamps, files = generate()
    gc.collect()
    for task in ['item-churn', 'item-ltv', 'user-churn']:
        x, train, z, idx, w, cols = assemble(task, stamps, files)
        if task == 'item-ltv':
            p = item_ltv(idx, x, train.ltv.to_numpy(np.float32), z, w, cols)
        else:
            p = classifier(task, idx, x, train.churn.to_numpy(np.float32), z, w, cols)
        B.put(task, for_task(task, idx, p), task != 'item-ltv')
        if task == 'user-churn':
            v = user_ltv(idx, x, train.ltv.to_numpy(np.float32), z, w, cols, p)
            B.put('user-ltv', for_task('user-ltv', idx, v), False)
        del x, z, train
        gc.collect()
    shutil.rmtree(files[0][0].parent)


if __name__ == '__main__':
    main()
