from stack_feats import *
import shutil


def assemble(task, files):
    yname, uid = {'user-badge': ('WillGetBadge', 'UserId'), 'user-engagement': ('contribution', 'OwnerUserId'),
        'post-votes': ('popularity', 'PostId')}[task]
    path = [f[1 if task == 'post-votes' else 0] for f in files]
    feat = [c for c in pl.read_parquet_schema(path[0]) if c not in ['Id', 'timestamp']]
    df = B.train(task)
    times = sorted(df.timestamp.unique())[-(len(path) - 1):]
    df = df[df.timestamp.isin(times)].sort_values(['timestamp', uid])
    x = np.empty((len(df), len(feat)), dtype='float32')
    y = df[yname].to_numpy(dtype=np.float32)
    t = df.timestamp
    q = B.query(task)
    wt = np.asarray(.9**(((B.cut - t).dt.days.to_numpy() - 91) / 91), dtype='float32')
    if task == 'user-badge':
        # A site-wide reputation change triggered an anomalous batch of badges.
        wt[t.between('2019-10-01', '2019-10-15')] = .06
    off = 0
    for p, d in zip(path, [*times, B.cut]):
        ids = (df.loc[t == d, uid] if d != B.cut else q[uid]).to_numpy(np.int64)
        tab = pl.read_parquet(p)
        at = pd.Index(tab['Id'].to_numpy()).get_indexer(ids)
        assert tab['timestamp'][0] == d
        val = tab.select(pl.col(feat).cast(pl.Float32)).to_numpy(order='c')
        if d == B.cut:
            z = val
            select = at
        else:
            val = val[at]
            val[at < 0] = -1
            x[off:off + len(ids)] = val
            off += len(ids)
        del val, tab
    assert off == len(y)
    log(task, 'assembled', x.shape)
    return x, y, z, wt, feat, select


def model(task, files):
    x, y, z, wt, feat, select = assemble(task, files)
    cl = task != 'post-votes'
    y1 = B.val(task) if VALID else None

    def ordered(p):
        return np.where(select < 0, .03 if cl else 0., p[select])

    def monitor(name, p):
        if VALID:
            p = ordered(p)
        if VALID:
            log(task, name, round(score(p, y1 if cl else (y1 > 0)), 7), 'mean', p.mean(), 'mae0',
                round(score((p > .5) * 1., y1, False), 8) if not cl else '')
    configs = [dict(it=325, max_depth=7, learning_rate=.075),
        dict(it=300, max_depth=6, learning_rate=.082, min_child_weight=14, colsample_bytree=.56)]
    if task == 'user-engagement':
        configs = [dict(it=161, max_depth=6, learning_rate=.07), dict(it=231, max_depth=5, learning_rate=.06),
            dict(it=172, max_depth=7, learning_rate=.052, colsample_bytree=.52)]
    elif task == 'user-badge':
        configs.append(dict(it=400, max_depth=7, learning_rate=.052, reg_lambda=7, min_child_weight=20,
            colsample_bytree=.5))
    ps = xgb_models(x, (y > 0).astype(np.float32), z, configs, wt, curve=monitor, cols=feat, bins=96, imp=16)
    p = np.mean(ps, axis=0)
    monitor('mean', p)
    if cl:
        from dense import train
        net = []
        for k in ['normal', 'rank']:
            net.append(train(x, y, z, wt, kind=k, repeat=2, rs=0, monitor=monitor))
        mlp = np.mean(net, axis=0)
        monitor('mlp', mlp)
        w = .60 if task == 'user-engagement' else .37
        pred = w * mlp + (1 - w) * p
        if task == 'user-badge':
            parts = badge_components(files, x, z, wt, feat)
            monitor('by badge family', parts)
            pred = .54 * pred + .46 * parts
        return ordered(pred)
    from vote import nb
    neural = nb(x, y, z, wt, feat)
    return ordered(votes(x, y, z, p, wt, neural, ordered))


def votes(x, y, z, p, wt, neural, ordered):
    # Model the survival function of votes conditional on at least 1 upvote.
    # For L1 loss we need only predict the counts where this crosses 1/2.
    tr = y > 0
    x = x[tr]
    y = y[tr]
    wt = wt[tr]
    probs = np.zeros((len(z), 15))
    probs[:, 0] = p
    for k in [2, 3, 4, 5, 6, 8, 10, 12, 15]:
        q = xgb_models(x, (y >= k).astype('float32'), z, [dict(it=195, max_depth=5, learning_rate=.06)], wt)[0]
        probs[:, k - 1] = p * q
    for i in [6, 8, 10]:
        probs[:, i] = (probs[:, i - 1] + probs[:, i + 1]) * .5
    probs[:, 12] = (2 * probs[:, 11] + probs[:, 14]) / 3
    probs[:, 13] = (probs[:, 11] + 2 * probs[:, 14]) / 3
    probs = .52 * probs + .48 * neural

    def median(th=.5):
        return (probs > th).sum(axis=1)
    if VALID:
        y1 = B.val('post-votes')
        for th in [.43, .46, .48, .5, .52, .54, .56, .58]:
            log('votes', th, score(ordered(median(th)), y1, False), np.sum(p > th))
    return median()


def badge_components(files, x, z, wt, feat):
    """Partition badge names by earning mechanism. Prior ownership of a
    question or post determines which auxiliary models are applicable.
    The main classifier still predicts all types for every account.
    """
    train = B.train('user-badge')
    times = sorted(train.timestamp.unique())[-(len(files) - 1):]
    df = train[train.timestamp.isin(times)].sort_values(['timestamp', 'UserId'])
    b = B.read('badges', timecol='Date')
    b = b[b.Date > times[0]].copy()
    b['timestamp'] = np.array(times)[np.searchsorted(times, b.Date, side='left') - 1]
    b = b[b.Date <= b.timestamp + 91 * DAY]

    def index(frame):
        return pd.MultiIndex.from_frame(frame[['timestamp', 'UserId']])
    at = index(df).get_indexer(index(b))
    view = b.Name.isin(['Popular Question', 'Notable Question', 'Famous Question'])
    year = b.Name == 'Yearling'
    vote = b.Name.str.contains('Nice |Good |Great |Favorite |Stellar |Guru|Enlightened|Necromancer', na=False)
    results = []
    for j, k in enumerate([view, year, vote, ~(view | year | vote)]):
        y = np.zeros(len(x), np.float32)
        y[at[(at >= 0) & k.to_numpy()]] = 1
        col = feat.index('questionN' if j == 0 else 'postN')
        if j < 3:
            sub = x[:, col] > 0
            eligible = z[:, col] > 0
            zz = z[eligible]
            xx = x[sub]
            w = wt[sub]
            y = y[sub]
        else:
            xx = x
            zz = z
            w = wt
            eligible = np.ones(len(z), bool)
        opts = [dict(it=226, max_depth=6, learning_rate=.066, min_child_weight=5),
            dict(it=270, max_depth=5, learning_rate=.06, min_child_weight=6)]
        pr = np.zeros(len(z))
        pr[eligible] = np.mean(xgb_models(xx, y, zz, opts, w, bins=96), axis=0)
        results.append(pr)
        del xx, zz
    return 1 - np.prod(1 - np.array(results), axis=0)


def main():
    files = generate()
    for task in ['user-engagement', 'post-votes', 'user-badge']:
        p = model(task, files)
        B.put(task, p, task != 'post-votes')
        gc.collect()
    shutil.rmtree(files[0][0].parent)


if __name__ == '__main__':
    main()
