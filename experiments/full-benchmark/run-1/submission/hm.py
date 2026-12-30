from hm_features import *
import shutil


def assemble(task, times, files):
    user = task == 'user-churn'
    key = UID if user else PID
    paths = [fs[0 if user else 1] for fs in files]
    cols = [c for c in pl.read_parquet_schema(paths[0]) if c != 'Id']
    full = B.train(task)
    frames = {t: g.set_index(key).iloc[:, -1] for t, g in full.groupby('timestamp')}
    lens = [pl.read_parquet(p, columns=['Id']).height for p in paths[:-1]]
    x = np.empty((sum(lens), len(cols)), np.float32)
    y = np.empty(len(x), np.float32)
    stamp = np.empty(len(x), np.int32)
    total = np.empty(len(x), np.float32)
    pos = 0
    for p, t in zip(paths, times):
        feat = pl.read_parquet(p)
        idx = pd.Index(feat['Id'].to_numpy())
        if t == times[-1]:
            z = feat.select(cols).to_numpy(order='c')
        else:
            sl = slice(pos, pos + len(idx))
            x[sl] = feat.select(cols).to_numpy(order='c')
            target = frames[t]
            y[sl] = target.reindex(idx)
            stamp[sl] = day(t)
            total[sl] = target.sum()
            pos += len(idx)
        del feat
    assert pos == len(x) and np.isfinite(y).all()
    log('assembled', task, x.shape, z.shape)
    at = idx.get_indexer(B.query(task)[key])
    assert np.min(at) >= 0
    return x, y, z, at, stamp, cols, total


def churn(x, y, z, at, t, cols, total):
    task = 'user-churn'

    def monitor(name, p):
        if VALID:
            log(task, name, round(score(p[at], B.val(task)), 7), p[at].mean())
    configs = [dict(it=320, max_depth=7, learning_rate=.075),
        dict(it=450, max_depth=6, learning_rate=.065, colsample_bytree=.5, subsample=.87)]
    wt = .987**((t.max() - t) / 7)
    preds = xgb_models(x, y, z, configs, wt.astype('float32'), curve=monitor, bins=96, imp=22, cols=cols)
    p = np.mean(preds, axis=0)
    from dense import train
    normal = train(x, y, z, wt=wt, kind='normal', epochs=8)
    p = .8 * p + .2 * normal
    return p[at]


def sales_scale(x, cols):
    feat = lambda k: x[:, cols.index(k)]
    return .28 * feat('sold7') + .17 * feat('sold14') / 2 + .24 * feat('ews2') + .21 * feat('ews4') + .1 * feat('ews9')


def sales(x, y, z, at, t, cols, total):
    task = 'item-sales'
    base = sales_scale(x, cols)
    bz = sales_scale(z, cols)
    f = lambda k: z[:, cols.index(k)]
    y = y * 1000

    def monitor(name, p):
        if VALID:
            pred = p.clip(0)[at] / 1000
            log(name, round(score(pred, B.val(task), False), 8), pred.sum())
    monitor('scale', bz)
    monitor('last', f('sold7'))
    # Week-level fluctuations in total activity create a common multiplicative
    # shock to sales. One component learns the share of the market instead.
    configs = [dict(objective='reg:absoluteerror', it=340, learning_rate=.068, max_depth=7, reg_lambda=2,
        min_child_weight=15, colsample_bytree=.68),
        dict(objective='reg:absoluteerror', it=355, learning_rate=.066, max_depth=6, reg_lambda=3,
        min_child_weight=24, colsample_bytree=.59)]
    models = []
    for i in [0, 1, 2]:
        b = base + 22
        v = bz + 22
        wt = (.992**((t.max() - t) / 7)) * (b.clip(20, 8000) / 100)**.69
        if i == 0:
            target = np.log((y + 12) / b)
            inv = lambda p: np.exp(p) * v - 12
        if i == 1:
            # Normalize each training label by aggregate transaction value in
            # that training week, then restore to a recent scale for inference.
            historical = x[:, cols.index('sum7')] / 1000
            target = np.log((y * (historical / total) + 12) / b)
            inv = lambda p: np.exp(p) * v - 12
        if i == 2:
            target = np.log(y + 10)
            inv = lambda p: np.exp(p) - 10
            wt = wt**.45
        cfg = configs if i == 0 else [configs[0]]
        pred = xgb_models(x, target, z, cfg, wt.astype('float32'), curve=lambda name,
            p: monitor(str(i) + '_' + name, inv(p)), bins=128, imp=16, cols=cols)
        model = np.mean([inv(p) for p in pred], axis=0).clip(0)
        monitor('model' + str(i), model)
        models.append(model)
    tree = .4 * models[0] + .37 * models[1] + .23 * models[2]
    from dense import train
    # A mixture of direct demand and share forecasts. Hide the calendar
    # and market size from a few members to reduce regime dependence.
    neural = []
    weight = (.997**((t.max() - t) / 7)) * (b.clip(20, 8000) / 100)**.69
    normalized = y * x[:, cols.index('sum7')] / 1000 / total
    for j, k in enumerate(['rank', 'normal', 'normal', 'normal']):
        if j == 1:
            time = [cols.index(k) for k in ['sum3', 'sum7', 'sum14trend', 'dom', 'pay', 'week', 'month',
                'shareMarket']]
            x[:, time] = 0
            z[:, time] = 0
        target = np.log(((normalized if j % 2 == 0 else y) + 12) / b)
        pred = train(x, target, z, wt=weight, kind=k, objective='mae', rs=j + 12, epochs=11)
        neural.append((np.exp(pred.clip(-4, 4)) * v - 12).clip(0))
    nn = np.mean(neural, axis=0)
    monitor('nn', nn)
    p = .64 * tree + .36 * nn * .97
    for scale in [.8, .85, .9, .95, 1., 1.05, 1.1, 1.15]:
        monitor('factor' + str(scale), p * scale)
    return (p[at].clip(0) / 1000)


def main():
    times, files = generate()
    gc.collect()
    for task, fn in [('item-sales', sales), ('user-churn', churn)]:
        pred = fn(*assemble(task, times, files))
        B.put(task, pred, task == 'user-churn')
        gc.collect()
    shutil.rmtree(files[0][0].parent)


if __name__ == '__main__':
    main()
