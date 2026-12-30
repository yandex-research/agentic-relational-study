"""Short-window ad browsing. Re-slice the event logs at one day intervals."""
from common import *
from scipy.special import logit, expit
C = pl.col
B = Bench('avito')
FIRST = pd.Timestamp('2015-04-25')
T = (B.cut - FIRST).days
U = 'UserID'
A = 'AdID'


def tcol(c):
    return ((C(c) - FIRST.to_pydatetime()).dt.total_seconds() / 86400).alias('t')


def load():
    users = B.scan('UserInfo').collect()
    us = users.columns[1:]
    users = users.with_columns([pl.len().over(c).alias(c + 'Freq') for c in us] + [pl.len().over(us[1:]).alias('configFreq')])
    ads = B.scan('AdsInfo').select(A, C('Price').clip(0, 1e8).log1p().alias('p'), C('CategoryID').alias('cat'),
        C('LocationID').alias('loc'), C('Title').str.len_chars().alias('len'), 'IsContext', 'Title').collect()
    context = ads.filter(C('IsContext') == 1).with_columns(dups=pl.len().over('Title'),
        similar=pl.len().over(['cat', 'p']), digits=C('Title').str.count_matches(r'\d'),
        latin=C('Title').str.count_matches(r'[a-zA-Z]'), nwords=C('Title').str.count_matches(' '),
        avgprice=C('p') - C('p').mean().over('cat'), catfreq=pl.len().over('cat')).drop('Title', 'IsContext',
        'loc')
    visit = B.scan('VisitStream', 'ViewDate').select(A, U, 'IPID',
        tcol('ViewDate')).drop_nulls(U).collect().join(ads.drop('Title', 'IsContext', 'len'), on=A,
        how='left').sort(U, 't', A)
    del ads
    phone = B.scan('PhoneRequestsStream', 'PhoneRequestDate').select(A, U,
        tcol('PhoneRequestDate')).drop_nulls(U).collect().sort(U, 't')
    search = B.scan('SearchInfo', 'SearchDate').select(U, 'SearchID', 'IPID', 'SearchQuery',
        C('LocationID').alias('loc'), C('CategoryID').alias('cat'), C('IsUserLoggedOn').alias('logged'),
        tcol('SearchDate')).collect()
    stream = B.scan('SearchStream', 'SearchDate').select('SearchID', A, C('IsClick').cast(pl.Int8).alias('y'),
        (C('Position') == 1).cast(pl.Int8).alias('top'), C('HistCTR').clip(.00005, .15).alias('ctr'),
        'ObjectType', tcol('SearchDate')).collect()
    imp = stream.filter(C('ObjectType') == 3).drop('ObjectType').join(search.select('SearchID', U, 'logged',
        C('cat').alias('qcat')), on='SearchID', how='left').sort(A, 't', 'SearchID')
    attr = stream.group_by('SearchID').agg(nreal=(C('ObjectType') == 1).sum(),
        npaid=(C('ObjectType') == 2).sum(), adnum=C(A).count(), y=C('y').sum(), display=C('ctr').count(),
        ctr=C('ctr').mean(), ctrmax=C('ctr').max(), ctrmin=C('ctr').min(),
        miss=(C('y').count() < C('ctr').count()).cast(pl.Int8))
    search = search.drop_nulls(U).join(attr, on='SearchID',
        how='left').with_columns(C('SearchQuery').str.len_chars().fill_null(0).alias('len'),
        C('y').fill_null(0)).sort(U, 't', 'SearchID')
    return users, visit, phone, search, context, imp

# Small DSL for naming aggregates.


def stats(key, d, expr, p=''):
    return d.group_by(key).agg(**{p + k: v for k, v in expr.items()})


def basic(d, t, p, kind):
    d = d.filter(C('t') <= t)
    t0 = C('t')
    r = t - t0
    day = t0.ceil().cast(pl.Int16)
    hour = (t0 % 1 * 24)
    n = pl.len()
    dn = day.n_unique()
    span = t0.max() - t0.min()
    expr = {'n': n, 'ago': r.min(), 'first': r.max(), 'span': span, 'days': dn, 'nper': n / dn,
        'speed': n / (span + 1), 'spd': n / (r.max() + 1), 'freq': dn / (r.max() + 1),
        'portion': dn / (1 + span), 'lasth': hour.last(), 'hour': hour.mean(), 'hrstd': hour.std(),
        'night': ((hour < 6) | (hour >= 22)).mean(), 'weekend': ((day % 7).is_in([1, 2])).mean()}
    for i in [1, 2, 4, 7]:
        sel = (r < i)
        expr[f'n{i}'] = sel.sum()
        if i > 1:
            expr[f'd{i}'] = day.filter(sel).n_unique()
            expr[f'prop{i}'] = sel.mean()
    if kind == 'phone':
        return stats(U, d, expr, p)
    cat = C('cat')
    loc = C('loc')
    ip = C('IPID')
    lag = t0.diff() * 86400
    sess = (lag > 1800).sum() + 1
    expr.update(ips=ip.n_unique(), locations=loc.n_unique(), ipRate=ip.n_unique() / dn, cat=cat.last(),
        loc=loc.last(), cat0=(cat == 0).mean(), variety=cat.n_unique(), ncat=n / cat.n_unique(), mins=lag.min(),
        meds=lag.median(), maxs=lag.max(), fast=(lag < 10).mean(), slow=(lag > 120).mean(), sessions=sess,
        nps=n / sess, sessrate=sess / dn, rps=n / ((t - r.min()) - (t - r.max()) + .1), laglast=lag.last(),
        hlate=(hour > 18).mean(), n3h=(r < .125).sum(), n1h=(r < 1 / 24).sum(), n4m=(r < 4 / 1440).sum())
    if kind == 'visit':
        ad = C(A)
        price = C('p')
        expr.update(ads=ad.n_unique(), npa=n / ad.n_unique(), duplicate=(ad == ad.shift()).mean(),
            adsess=ad.n_unique() / sess, adper=ad.n_unique() / dn, adrec=ad.filter(r < 4).n_unique(),
            lastprice=price.last(), price=price.mean(), pstd=price.std(), pmax=price.max(), pmin=price.min(),
            pnul=price.is_null().mean(), cchange=(cat != cat.shift()).mean(), move=(loc != loc.shift()).mean())
    if kind == 'search':
        ctr = C('ctr')
        y = C('y')
        im = C('display')
        qs = C('SearchQuery')
        li = C('logged')
        expr.update(uniq=qs.n_unique(), query=qs.is_not_null().mean(), qlen=C('len').mean(), logged=li.mean(),
            loglast=li.last(), samecat=(cat == cat.shift()).mean(), paid=C('npaid').mean(),
            real=C('nreal').mean(), realrate=(C('nreal') > 0).mean(), im=im.sum(), im_avg=im.mean(),
            missrate=C('miss').mean(), clicks=y.sum(), cdays=day.filter(y > 0).n_unique(),
            lastclick=r.filter(y > 0).min(), clickrate=y.mean(), clickps=y.sum() / sess, clickpd=y.sum() / dn,
            clicked=(y > 0).mean(), adjrate=(y.sum() + .25) / (im.sum() + 35), ctr=ctr.mean(),
            ctrlog=ctr.log().mean(), ctrstd=ctr.std(), mxctr=ctr.max(), mnctr=ctr.min(), ctrmd=ctr.median(),
            ctrsum=(ctr * im).sum(), ctrmax=C('ctrmax').mean(), ctrmin=C('ctrmin').mean(), lastctr=ctr.last(),
            ctrx=ctr.mean() * n / (r.max() + 1), perday=(ctr * im).sum() / dn)
        for i in [2, 4, 7]:
            expr[f'y{i}'] = y.filter(r < i).sum()
            expr[f'ctr{i}'] = ctr.filter(r < i).mean()
            expr[f'rate{i}'] = y.filter(r < i).mean()
        for k in [12, 22, 34, 38, 47, 60, 41, 26, 28, 2]:
            expr['qcat' + str(k)] = (cat == k).mean()
    # Distribution over active days is useful for distinguishing actual sessions from one-off ad views.
    daily = d.with_columns(day.alias('d')).group_by(U, 'd').agg(n.alias('n'),
        *( [C(A).n_unique().alias('ad')] if kind == 'visit' else [C('y').sum().alias('ys')] )).sort(U, 'd')
    k = C('n')
    z = C('ad' if kind == 'visit' else 'ys')
    daystats = stats(U, daily,
        dict(nmax=k.max(), nmin=k.min(), nmed=k.median(), nstd=k.std(), lastn=k.last(), one=(k == 1).mean(),
        twop=(k > 2).mean(), tenp=(k >= 10).mean(), lastz=z.last(), zmax=z.max(), zmin=z.min(), zmean=z.mean(),
        zm1=(z <= 1).mean(), zm0=(z == 0).mean(), zm2=(z >= 2).sum(),
        zstable=((z > 1).sum() + 1) / (pl.len() + 2)), p)
    return stats(U, d, expr, p).join(daystats, on=U)


def userfeatures(user, visit, phone, search, t):
    # Empirical cost of a search in the user's preferred categories.
    s = search.filter(C('t') <= t)
    ct = s.group_by('cat').agg(catCTR=(C('y').sum() + 12) / (pl.len() + 1200), catLog=C('logged').mean(),
        catDisp=C('display').mean())
    lt = s.group_by('loc').agg(locCTR=(C('y').sum() + 22) / (pl.len() + 2200), locFreq=pl.len())
    ct_features = []
    for k, rel in [('v', visit), ('s', s)]:
        b = rel.filter(C('t') <= t).join(ct, on='cat', how='left').join(lt, on='loc', how='left')
        ct_features.append(stats(U, b,
            dict(ct=C('catCTR').mean(), ctmin=C('catCTR').min(), ctlog=C('catLog').mean(),
            ctsum=C('catCTR').sum(), ctsd=C('catCTR').std(), dsp=C('catDisp').mean(), lc=C('locCTR').mean(),
            lf=C('locFreq').mean()), k))
    v = basic(visit, t, 'v', 'visit')
    s = basic(search, t, 's', 'search')
    h = basic(phone, t, 'p', 'phone')
    x = user.join(v, on=U, how='left').join(s, on=U, how='left').join(h, on=U, how='left')
    for cf in ct_features:
        x = x.join(cf, on=U, how='left')
    x = x.with_columns(
        clickover=(C('sclicks') + .5) / (C('sctsum') + .5),
        visitcost=C('vct') * C('sn') / (C('sdays') + .5),
        searchcost=C('sctsum') / (C('sdays') + .5))
    ratios = {}
    for k in ['n', 'sessions', 'days', 'first', 'n2', 'n4', 'variety', 'nps', 'nper', 'ago', 'spd', 'nmax', 'lastn']:
        ratios['ratio' + k] = (C('v' + k).fill_null(0) + .5) / (C('s' + k).fill_null(0) + .5)
    x = x.with_columns(**ratios, hassearch=C('sn').is_not_null(), hasvisit=C('vn').is_not_null(),
        history=pl.lit(t), dow=pl.lit(t % 7), more=C('vago') - C('sago'), phoneRate=C('pn') / C('vn'),
        clickPerVisit=C('sclicks') / C('vn'), pr=C('pn') / C('vads'), rel=C('pago') - C('vago'))
    return x


def adfeatures(ads, imp, t):
    d = imp.filter(C('t') <= t)
    xt = C('t')
    n = pl.len()
    r = t - xt
    day = r.floor().cast(pl.Int16)
    y = C('y')
    ctr = C('ctr')
    top = C('top')
    user = C(U)
    nd = day.n_unique()
    span = xt.max() - xt.min()
    gap = xt.diff()
    hr = xt % 1
    feats = dict(n=n, ago=r.min(), first=r.max(), span=span, days=nd, maxgap=gap.max(), medgap=gap.median(),
        gap=gap.tail(20).mean(), hour=hr.mean(), hourstd=hr.std(), dense=nd / (span + 1), nper=n / nd,
        nage=n / (r.max() + 1), nspan=n / (span + .25), clicks=y.sum(), cr=y.mean(),
        cr2=(y.sum() + 1) / (n + 100), cr3=(y.sum() + ctr.mean() * 200) / (n + 200),
        lastclick=r.filter(y > 0).min(), qcat=C('qcat').n_unique(), lastcat=C('qcat').last(),
        logged=C('logged').mean(), users=user.n_unique(), uRate=user.n_unique() / n, ctrlog=ctr.log().mean(),
        ctrstd=ctr.std(), ctrlo=ctr.min(), ctrhi=ctr.max(), ctrmd=ctr.median(), ctr=ctr.mean(),
        ctrLast=ctr.last(), ctrTop=ctr.filter(top == 1).mean(), ctrBot=ctr.filter(top == 0).mean(),
        ctrLastN=ctr.tail(8).mean(), ctrdiff=ctr.diff().abs().mean(), toprate=top.mean(),
        ctrX=(ctr * top).mean(), ctrY=(ctr * (1 - top)).mean(), miss=(y.is_null()).mean(), ctrexp=ctr.sum() / nd)
    for w in [0.25, .5, 1, 2, 3, 4, 7, 10]:
        sel = r < w
        p = 'r' + str(w).replace('.', '_')
        nw = sel.sum()
        feats[p] = nw
        feats[p + 'd'] = nw / w
        feats[p + 'n'] = nw / n
        feats[p + 'x'] = nw / (w + .01) / (n / (r.max() + 1))
        if w in [1, 2, 4, 7]:
            feats[p + 'y'] = y.filter(sel).sum()
            feats[p + 'cr'] = y.filter(sel).mean()
            feats[p + 'ctr'] = ctr.filter(sel).mean()
            feats[p + 'est'] = ctr.filter(sel).sum() / w
            feats[p + 'top'] = top.filter(sel).mean()
            feats[p + 'u'] = user.filter(sel).n_unique()
            feats[p + 'days'] = day.filter(sel).n_unique()
    for i in range(1, 8):
        feats[f'day{i}'] = (day == i).sum()
    for w in [.35, 1, 2, 4, 8]:
        weight = (-r / w).exp()
        p = 'e' + str(w).replace('.', '_')
        feats[p] = weight.sum() / w
        feats[p + 'ctr'] = (weight * ctr).sum() / weight.sum()
        feats[p + 'imp'] = weight.sum() / w / (1 - (-r.max().clip(.5, 1000) / w).exp())
    a = stats(A, d, feats)
    daily = d.with_columns(day.alias('d')).group_by(A, 'd').len().group_by(A).agg(dmax=C('len').max(),
        dmin=C('len').min(), dmed=C('len').median(), dstd=C('len').std(), dmean=C('len').mean())
    return ads.join(a, on=A, how='left').join(daily, on=A, how='left').with_columns(history=pl.lit(t),
        dow=pl.lit(t % 7), dcoef=C('dstd') / C('dmean'), diff=C('r1') / (C('r4') + 1),
        recent=C('r2') / (C('r7') + 1), diffC=C('r2ctr') / C('ctr'))

TASKS = ['user-visits', 'user-clicks', 'ad-ctr']


def examples(short=False):
    tasks = TASKS[:1] if short else TASKS
    users, v, p, s, a, i = load()
    log('read', T)
    pieces = [[] for _ in tasks]
    for t in [*range(4 if short else 2, T - 3), T]:
        vv, pp, ss = [f.filter(C('t') > t - 7) for f in [v, p, s]] if short else (v, p, s)
        ux = userfeatures(users, vv, pp, ss, t)
        if not short:
            ax = adfeatures(a, i, t)
        if t < T:
            window = (C('t') > t) & (C('t') <= t + 4)
            labs = [v.filter(window).group_by(U).agg(C(A).drop_nulls().n_unique().alias('target')),
                s.filter(window).group_by(U).agg(C('y').sum().alias('target')),
                i.filter(window).group_by(A).agg((C('y').sum() / pl.len()).alias('target')).filter(C('target') > 0)]
        for k, task in enumerate(tasks):
            key = A if k == 2 else U
            b = labs[k].sort(key) if t < T else (a if key == A else users).select(key).sort(key).with_columns(pl.lit(None).alias('target'))
            f = b.join(ax if key == A else ux, on=key, how='left', maintain_order='left').cast(pl.Float32)
            pieces[k].append(f)
        log(t, [(len(ps[-1]), ps[-1]['target'].mean()) for ps in pieces])
    for ps in pieces:
        df = pl.concat(ps)
        yield df.to_pandas()


def model(df, task, short=False):
    cl = task != 'ad-ctr'
    y = df.pop('target').to_numpy()
    tr = np.isfinite(y)
    key = U if cl else A
    idx = pd.Index(df.pop(key)[~tr].to_numpy(dtype=np.int64))

    def select(p):
        return pd.Series(p, index=idx).reindex(B.query(task)[key]).fillna(.04 if cl else .025).to_numpy()
    if cl:
        volume = y[tr].copy()
        y = (y > 1).astype('float32')
        h = df.history.clip(upper=7) if short else df.history
        norm = {}
        for k in ['sn', 'sim', 'sdays', 'sclicks', 'scdays', 'szm2', 'sctrsum', 'vn', 'vads', 'vdays', 'vzm2',
            'ssessions', 'vsessions', 'pn', 'svariety', 'vvariety']:
            norm[k + 'adj'] = df[k] * 10 / h
            norm[k + 'p'] = (df[k] + .5) / (h + 1)
        df = pd.concat([df, pd.DataFrame(norm, index=df.index)], axis=1)
    f = df.replace([np.inf, -np.inf], np.nan).fillna(-1)
    x, z = f[tr], f[~tr]
    y = y[tr]

    def monitor(name, p):
        if VALID:
            log(task, name, '%.7f' % score(select(p), B.val(task), cl), np.round(np.quantile(p, [.1, .5, .9]), 5))
        return p
    if cl:
        click = task == 'user-clicks'
        preds = []
        for j in range(3 if short else 5):
            wt = np.minimum(x.history / 7, 1).to_numpy()**(j % 3)
            xa, za = (x.drop(columns=['history', 'dow']),
                z.drop(columns=['history', 'dow'])) if j % 2 == 0 else (x, z)
            p = cat(xa, y, za, [135, 230, 225][j % 3], depth=[5, 4, 6][j % 3], lr=.045, rs=j, wt=wt,
                imp=18 if j == 0 else 0, l2_leaf_reg=6, random_strength=2, rsm=.35)
            preds.append(monitor('cat' + str(j), p))
        ca = monitor('cat', np.mean(preds, axis=0))
        ps = []
        for j in range(4):
            xa, za = (x.drop(columns=['history', 'dow']),
                z.drop(columns=['history', 'dow'])) if j % 3 != 1 else (x, z)
            wt = np.minimum(x.history / 7, 1).to_numpy()**(j % 3)
            p = light(xa, y, za, 100, leaves=9, lr=.045, rs=j, wt=wt, feature_fraction=.35, bagging_fraction=.7,
                bagging_freq=1, min_data_in_leaf=270, lambda_l2=10, imp=15 if j == 0 else 0)
            ps.append(p)
        li = monitor('lgb', np.mean(ps, axis=0))
        direct = .36 * ca + .64 * li if click else .45 * ca + .55 * li
        if short:
            return select(direct)
        # Also estimate other thresholds and log volume. This uses the
        # distinction between habitual customers and one-off interactions
        # even within the same class. Intercepts use training data alone.
        logodds = logit(direct.clip(.00001, .99999))
        base = logit(y.mean())
        aux = []
        for target, loss in [(np.log1p(volume), 'rmse'), ((volume > 0 if click else volume >= 4), 'binary')]:
            preds = []
            for j in range(4):
                wt = np.minimum(x.history / 7, 1).to_numpy()**(j % 3)
                xa, za = (x.drop(columns=['history', 'dow']),
                    z.drop(columns=['history', 'dow'])) if j % 3 != 1 else (x, z)
                preds.append(light(xa, target, za, 119, leaves=14, lr=.05, loss=loss, rs=j, wt=wt,
                    feature_fraction=.42, bagging_fraction=.72, bagging_freq=1, min_data_in_leaf=200,
                    lambda_l2=5))
            p = np.mean(preds, axis=0)
            if loss == 'binary':
                shift = (logit(p.clip(.00001, .99999)) - logit(target.mean())) * (1.5 if click else .8)
            else:
                shift = 1.32 * np.log(p.clip(.001) / target.mean()) if click else .9 * (p - target.mean())
            aux.append(base + shift)
        logodds = .56 * logodds + .20 * aux[0] + .24 * aux[1]
        return select(expit(logodds))
    else:
        # Robust multiplicative model for the wide dynamic range in CTR.
        ps = []
        for j in range(9):
            wt = np.minimum(x.history / 6, 1).to_numpy()**(1 + j % 3)
            p = cat(x, np.log(y), z, 245, [4, 5, 6][j % 3], .063, loss='MAE' if j < 6 else 'RMSE', wt=wt, rs=j,
                rsm=.5, imp=15 if j == 0 else 0)
            ps.append(p)
        ca = monitor('cat', np.exp(np.mean(ps, axis=0)))
        li = monitor('lgb',
            np.exp(np.mean([light(x, np.log(y), z, 180, leaves=12, lr=.05, loss='regression_l1', rs=i,
            min_data_in_leaf=32, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1) for i in range(4)],
            axis=0)))
        raw = df.replace([np.inf, -np.inf], np.nan)
        q = []
        for j in [0, 1, 3, 4]:
            v = raw if j % 2 == 0 else f
            i = np.ones(len(y), bool) if j % 3 == 0 else x.history.to_numpy() >= 4
            q.append(np.exp(pfn(v[tr].iloc[i], np.log(y[i]), v[~tr], cl=False, est=4, rs=j)))
        pf = monitor('pfn', np.mean(q, axis=0))
        return select(.35 * ca + .34 * li + .31 * pf)


if __name__ == '__main__':
    p7 = model(next(examples(short=True)), TASKS[0], True)
    for task, df in zip(TASKS, examples()):
        p = model(df, task)
        if task == TASKS[0]:
            p = .69 * p + .31 * p7
        B.put(task, p, task != 'ad-ctr')
