"""Clinical trial tasks. Model the two different study success definitions,
including a discrete-time reporting hazard to map the second one to sites."""
from trial_data import *
from trial_more import clinical, graph_features
from scipy.special import expit, logit


def asof(ft, when, sd):
    start = sd.loc[ft.index]
    t = (pd.Series(when, index=ft.index) if not isinstance(when, pd.Series) else when)
    t = t.reindex(ft.index)
    x = ft.copy()
    age = ((t - start).dt.days / 365.25).clip(lower=0)
    x['age'] = age
    x['yr'] = t.dt.year
    x['post'] = x.yr >= 2017
    x['dur_per_person'] = (age + .5) / ft.enrollment.clip(lower=1)
    x['dur_per_site'] = (age + .5) / (ft.nsites.fillna(0) + 1)
    x['accrual'] = ft.persite / (age + .5)
    x['exposure'] = ft.enrollment * (age + .5)
    return x.astype('float32')


def report_model(ft, sd, oa, end):
    """P(trial will report valid primary tests next year | still at risk).
    Numerical negative subsampling, corrected on the odds scale.
    """
    rng = np.random.default_rng(42)
    train = []
    labels = []
    neg = .075
    known = end.reindex(ft.index).fillna(pd.Timestamp('2099-12-01'))
    a = oa.date.reindex(ft.index)
    d = pd.Timedelta(365, 'D')
    for i in range(1, 10):
        t = B.cut - i * d
        sel = (sd <= t) & (known > t)
        y = a.gt(t) & a.le(t + d)
        sel &= (rng.uniform(size=len(ft)) < neg) | y
        train.append(asof(ft[sel], t, sd))
        labels.append(y[sel])
    x = pd.concat(train)
    y = pd.concat(labels).values * 1.
    z = asof(ft, B.cut, sd)
    x = x.fillna(-1)
    z = z.fillna(-1)
    log('report', x.shape, y.mean())
    pr = []
    for i in range(2):
        pr.append(cat(x, y, z, 390, depth=7 - i, lr=.08, rs=i, l2_leaf_reg=3, rsm=.45, imp=14 if not i else 0))
    p = np.mean(pr, axis=0)
    hazard = pd.Series(expit(logit(p) + np.log(neg)), index=ft.index)
    hazard[known <= B.cut] = 0
    return hazard


def label_time(dates):
    age = (B.cut - dates).dt.days
    return B.cut - pd.to_timedelta((age // 365 + 1) * 365, unit='D')


def err(p, task):
    pred = p.reindex(B.query(task)[ID]).values
    return score(pred, B.val(task), task == 'study-outcome')


def clinical_models(ft, sd, oa, ae, end, task, extra):
    cl = task != 'study-adverse'
    y0 = oa if cl else ae
    # Compute item features on the frozen DB. For direct study tasks we
    # only have to evaluate the predictor on the requested feature vectors.
    # Site forecasting uses the entire at-risk graph, never a set of study queries.
    if task == 'site-success':
        z0 = asof(ft.loc[~ft.index.isin(end.index)], B.cut, sd)
    else:
        z0 = asof(ft.loc[ft.index.isin(B.query(task)[ID])], B.cut, sd)
    t0 = label_time(y0.date)
    x0 = asof(ft.reindex(y0.index), t0, sd)
    # Model adverse event *intensity*. We transform back for MAE on counts.
    ex = x0.enrollment.fillna(100).clip(lower=1).to_numpy()
    ez = z0.enrollment.fillna(100).clip(lower=1).to_numpy()
    recency = np.minimum(1, np.maximum(.0, (x0.yr.to_numpy() - 2010) * .15))
    log(task, 'samples', x0.shape, z0.shape)
    if cl:
        y = y0['any' if task == 'study-outcome' else 'all'].to_numpy()
    else:
        y = y0.affected.to_numpy().clip(0, ex * 2.5)

    def monitor(name, p):
        s = pd.Series(p, index=z0.index)
        if VALID and task != 'site-success':
            log(task, name, round(err(s, task), 6))
        return s

    def transform(c):
        if cl:
            return y, lambda p: p
        if c == 0:
            return np.log1p(y), lambda p: np.expm1(p)
        if c == 1:
            return np.log((y + .55) / (ex + 1)), lambda p: np.exp(p) * (ez + 1) - .55
        if c == 2:
            return np.arcsinh(y) - np.log(ex), lambda p: np.sinh(p + np.log(ez))
        if c == 3:
            return np.sqrt(y / (ex + 1)), lambda p: np.maximum(p, 0)**2 * (ez + 1)

    def clip(a):
        return a if cl else np.clip(a, 0, ez * 2.3)

    def cb():
        ps = []
        x = x0.fillna(-1)
        z = z0.fillna(-1)
        for j in range(9):
            v, dec = transform([0, 1, 1, 2, 0, 2, 3, 1, 3][j])
            if cl:
                loss = 'Logloss'
                wt = .85 + recency * .15 if j % 2 == 0 else .55 + .45 * recency
                it = [175, 225, 164][j % 3]
            else:
                loss = 'MAE'
                wt = .35 + recency * .65 if j % 2 == 0 else .65 + .35 * recency
                it = [350, 440, 500][j % 3]
            p = cat(x, v, z, it, depth=[5, 6, 7][j % 3], lr=.045 if cl else .065, rs=22 + j, loss=loss, wt=wt,
                imp=17 if j == 0 else 0, rsm=.45, l2_leaf_reg=4, random_strength=1.5)
            pred = clip(dec(p))
            ps.append(pred)
            if j < 4:
                monitor('cb' + str(j), pred)
        return monitor('cat', np.mean(ps, axis=0) if cl else np.median(ps, axis=0))

    def lgb():
        ps = []
        for j in range(5):
            v, dec = transform([0, 1, 2, 3, 1][j])
            loss = 'binary' if cl else 'regression_l1'
            p = light(x0, v, z0, 125 if cl else 300, leaves=12 if cl else 26, lr=.048, loss=loss, rs=j,
                feature_fraction=.42, bagging_fraction=.8, bagging_freq=1, min_data_in_leaf=42,
                lambda_l2=3 if cl else 0, wt=.55 + .45 * recency)
            ps.append(clip(dec(p)))
        return monitor('lgb', np.mean(ps, axis=0) if cl else np.median(ps, axis=0))

    def foundation():
        ps = []
        for j in range(4):
            v, dec = transform([1, 0, 2, 1][j])
            x = x0
            z = z0
            if not cl:
                w = .25 + .75 * recency
                ind = np.random.default_rng(j).choice(len(x), 15400, replace=False, p=w / w.sum())
                x = x0.iloc[ind]
                v = v[ind]
            # Keep compact features for the in-context learner
            if j % 2:
                cols = [k for k in x if (x[k].nunique() > 2 or x[k].fillna(0).mean() > .04 or k.startswith('key_'))]
                x = x[cols].fillna(-1)
                z = z[cols].fillna(-1)
            p = pfn(x, v, z, cl=cl, est=3, rs=j + 77, batch=512)
            ps.append(clip(dec(p)))
            monitor('pf' + str(j), ps[-1])
        return monitor('pfn', np.mean(ps, axis=0) if cl else np.median(ps, axis=0))

    def enhanced():
        x = x0.join(extra)
        z = z0.join(extra)
        if cl:
            # Change the training mix (tilt toward large multicenter trials
            # in some fits) and add graph/clinical characterization.
            ns = x.nsites.fillna(1).to_numpy().clip(1, 500)
            ps = []
            for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
                wt = .75 + .25 * recency
                if i % 5 == 1:
                    wt = ns**.36 * wt
                    wt /= wt.mean()
                if i % 5 == 2:
                    wt = .18 + .82 * recency
                if i % 5 == 3:
                    wt = wt * (.5 + .5 * (ns >= 5))
                if i % 5 == 4:
                    wt = wt * (.3 + .7 * (ns >= 10)) * (.4 + .6 * recency)
                if i < 5:
                    p = cat(x.fillna(-1), y, z.fillna(-1), 180, 5, .048, rs=22 + i, wt=wt, rsm=.4,
                        random_strength=1.5)
                else:
                    p = light(x, y, z, 123, leaves=12, lr=.05, rs=i, feature_fraction=.42, bagging_fraction=.84,
                        bagging_freq=1, min_data_in_leaf=42, lambda_l2=3, wt=wt)
                ps.append(p)
            return monitor('enhanced', np.mean(ps, axis=0))
        # Alternate in-context training populations for incidence prediction.
        ps = []
        for j in [0, 1, 2, 3, 7, 8]:
            w = .25 + .75 * recency
            if j % 3 == 0:
                w = w * np.sqrt(ex.clip(10, 7000))
            if j % 3 == 1:
                w = w * (1 + 4 * x.post.to_numpy())
            sel = np.random.default_rng(j + 5).choice(len(y), size=13500, replace=False, p=w / w.sum())
            xt = x.iloc[sel]
            zt = z
            if j % 2:
                use = [k for k in xt if xt[k].nunique() > 2 or xt[k].mean() > .035 or k.startswith('term_') or k.startswith('key_')]
                xt = xt[use].fillna(-1)
                zt = z[use].fillna(-1)
            v, dec = transform(0 if j % 5 in [0, 2] else 1)
            p = pfn(xt, v[sel], zt, cl=False, est=3, rs=j + 87, batch=512)
            ps.append(clip(dec(p)))
            log('alternate context', j)
        return monitor('enhanced', np.median(ps, axis=0))
    ps = {}
    for k, fn in [('cb', cb), ('lgb', lgb), ('pf', foundation), ('enhanced', enhanced)]:
        if k == 'pf' and task == 'site-success':
            continue
        ps[k] = fn()
    return pd.DataFrame(ps)


def sites(hazard, prob):
    # A study with several locations of the same name can contribute
    # several terms to the average in the task definition.
    edge = B.read('facilities_studies', timecol='date')
    edge['q'] = edge.nct_id.map(hazard)
    edge = edge[edge.q > 0].copy()
    edge['p'] = edge.nct_id.map(prob)
    edge['w'] = edge.q / (1 - edge.q.clip(0, .99))**.45
    edge['pos'] = edge.w * edge.p
    g = edge.groupby('facility_id')
    p = g.pos.sum() / g.w.sum()
    # Extremely large sites: the median tends to the mean. For small
    # sites the future fraction is usually 0 or 1; take a soft median.
    n = g.q.sum()
    pred = (.5 + (p - .455) * (1 + 18 / (1 + n)**2)).clip(0, 1)
    return pred


def main():
    ft, doc, sd = make_base()
    log('data ready')
    oa, ae, end = endpoints()
    hazard = report_model(ft, sd, oa, end)
    log('report hazard', hazard.sum())
    tx = text_feats(ft, doc, oa, ae)
    extra = clinical(ft, doc).join(graph_features(ft, doc, oa, ae))
    ft = ft.join(tx)
    del doc
    gc.collect()
    for task in ['study-outcome', 'site-success', 'study-adverse']:
        pp = clinical_models(ft, sd, oa, ae, end, task, extra)
        if task == 'study-outcome':
            p = .2 * pp.cb + .1 * pp.lgb + .3 * pp.pf + .4 * pp.enhanced
        elif task == 'study-adverse':
            # Mild calibration of the right tail (death reporting changed in 2017).
            p = (.1 * pp.cb + .1 * pp.lgb + .5 * pp.pf + .3 * pp.enhanced) * 1.12
        else:
            p = .29 * pp.cb + .41 * pp.lgb + .3 * pp.enhanced
        if task == 'site-success':
            if VALID:
                for k, s in pp.items():
                    log('sites', k,
                        score(sites(hazard, s).reindex(B.query(task).facility_id).fillna(.45), B.val(task),
                        False))
            pred = sites(hazard, p).reindex(B.query(task).facility_id).fillna(.45)
        else:
            pred = p.reindex(B.query(task)[ID]).fillna(.58 if task == 'study-outcome' else 2.)
        B.put(task, pred, task == 'study-outcome')


if __name__ == '__main__':
    main()
