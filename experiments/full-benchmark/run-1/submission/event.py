"""RSVP models: user habits, user graph, event reach and local communities."""
from common import *
from scipy import sparse
B = Bench('event')
C = pl.col
D = pd.Timedelta(1, 'D')


def data():
    ua = B.read('users', timecol='joinedAt').set_index('user_id')
    friends = B.scan('user_friends').drop_nulls('user')
    fr = friends.group_by('user').len().collect().to_pandas().set_index('user').len.sort_index()
    pairs = friends.drop_nulls().collect().to_pandas()
    e = B.scan('events', 'start_time').select('event_id', 'user_id', 'start_time', 'country', 'city', 'lat',
        'lng').collect().to_pandas()
    a = B.scan('event_attendees', 'start_time').with_columns((C('status') == 'yes').cast(pl.Int32).alias('y'),
        (C('status') == 'invited').cast(pl.Int32).alias('i'), (C('status') == 'maybe').cast(pl.Int32).alias('m'))
    size = a.group_by('event').agg(n=pl.len(), yn=C('y').sum(), invit=C('i').sum(), mn=C('m').sum(),
        known=C('user_id').count()).collect()
    att = a.drop_nulls('user_id').join(size.lazy(),
        on='event').collect().to_pandas().sort_values(['start_time', 'event', 'user_id', 'status'])
    att = att.join(e.set_index('event_id').drop(columns='start_time').rename(columns={'user_id': 'host'}),
        on='event')
    att['r'] = att.y + att.m
    att['no'] = (att.status == 'no').astype(int)
    att['positive'] = (att.yn + att.mn - att.r + 1) / (att.n + 6)
    att['respond'] = 1 - (att.invit - att.i + 4) / (att.n + 4)
    att['reach'] = (att.known - 1) / att.n
    att['local'] = (att.known > 2) * 1.
    att['wd'] = att.start_time.dt.dayofweek
    att['isweekend'] = (att.wd >= 5) * 1.
    att['hour'] = att.start_time.dt.hour
    att['hosted'] = (att.user_id == att.host) * 1.
    att['own'] = att.host.notna() * 1.
    att['same'] = att.status.eq(att.groupby('user_id').status.shift()).astype(float)
    interest = B.read('event_interest', timecol='timestamp').join(e.set_index('event_id').start_time, on='event')
    host = e.dropna(subset='user_id')[['user_id', 'start_time']]
    return ua, fr, pairs, att, interest, host


def features(d, t):
    ua, fr, pairs, a0, i0, h0 = d
    u = ua[ua.joinedAt <= t].copy()
    a = a0[a0.start_time <= t].copy()
    h = h0[h0.start_time <= t]
    ix = fr.index.union(u.index).union(pd.Index(a.user_id.unique()))
    df = pd.DataFrame(index=ix)
    df['friends'] = fr
    df['female'] = u.gender.map({'female': 1, 'male': 0})
    df['age'] = 2012 - u.birthyear.where(u.birthyear.between(1930, 2002))
    df['tz'] = u.timezone
    df['signup'] = (t - u.joinedAt) / D
    df['joinhour'] = (u.joinedAt.dt.hour + u.timezone / 60) % 24
    df['joinweekend'] = (u.joinedAt.dt.dayofweek >= 5) * 1.
    df['recentJoins'] = u.joinedAt.dt.floor('D').map(u.joinedAt.dt.floor('D').value_counts())
    for loc in ['en_US', 'en_GB', 'id_ID', 'es_ES', 'es_LA', 'fr_FR']:
        df[loc] = u.locale.eq(loc) * 1.
    df['localeN'] = u.locale.map(u.locale.value_counts())
    df['tzN'] = u.timezone.map(u.timezone.value_counts())
    df['placeN'] = u.location.map(u.location.value_counts())
    df['place'] = u.location.str.len()
    df['host'] = h.groupby('user_id').size()
    df['hostago'] = (t - h.groupby('user_id').start_time.max()) / D
    i = i0[i0.timestamp <= t].copy()
    i['outstanding'] = (i.start_time.isna() | (i.start_time > t)) * 1.
    i['pending'] = i.outstanding * i.invited
    ip = i.groupby('user')
    df['interestN'] = ip.size()
    df['interestAgo'] = (t - ip.timestamp.max()) / D
    for k in ['invited', 'interested', 'not_interested', 'pending', 'outstanding']:
        df['int' + k] = ip[k].sum()
    a['ago'] = (t - a.start_time) / D
    a['week'] = a.ago.floordiv(7).astype(int)
    a['reljoin'] = a.user_id.map(df.signup) - a.ago
    a['after'] = (a.reljoin >= 0) * 1.
    g = a.groupby('user_id')
    tot = g.size()
    feat = {'n': tot, 'ago': g.ago.min(), 'first': g.ago.max(), 'span': g.ago.max() - g.ago.min(),
        'weeks': g.week.nunique(), 'r_total': g.r.sum()}
    feat['intensity'] = tot / (feat['first'] + 7) * 7
    feat['perweek'] = tot / feat['weeks']
    feat['tjoin'] = feat['first'] - df.signup
    for f in ('y', 'm', 'no', 'r', 'i'):
        att = a[a[f] == 1].groupby('user_id')
        feat[f + 'n'] = g[f].sum()
        feat[f + 'age'] = att.ago.min()
        feat[f + 'weeks'] = att.week.nunique()
        feat[f + 'rate'] = g[f].mean()
        feat[f + 'last'] = g[f].last()
        base = {'y': .11, 'm': .05, 'no': .07, 'r': .16, 'i': .77}[f]
        feat[f + 'prop'] = (g[f].sum() + base * 4) / (tot + 4)
        feat[f + 'speed'] = g[f].sum() / (feat['first'] + 7) * 7
    feat['rshare'] = (feat['rn'] + .5) / (feat['rn'] + feat['in'] + 2)
    feat['resp'] = (feat['rn'] + 1) / (feat['rn'] + feat['non'] + 1.5)
    feat['r_active'] = feat['rweeks'] / feat['weeks']
    feat['i_active'] = feat['iweeks'] / feat['weeks']
    feat['wkrate'] = (feat['rweeks'].reindex(tot.index).fillna(0) + .4) / (feat['weeks'] + 1)
    for k in ['n', 'known', 'yn', 'respond', 'positive', 'reach', 'local', 'isweekend', 'hour', 'hosted', 'own',
        'after', 'same', 'lat', 'lng']:
        feat[k + '_mean'] = g[k].mean()
        if k in ['n', 'known', 'positive', 'lat', 'lng']:
            feat[k + '_min'] = g[k].min()
            feat[k + '_max'] = g[k].max()
    feat['r_bias'] = feat['rrate'] - feat['positive_mean']
    feat['r_lift'] = (feat['rn'] + .4) / (g.positive.sum() + .4)
    feat['weekendN'] = g.wd.nunique()
    feat['cityN'] = g.city.nunique()
    feat['countryN'] = g.country.nunique()
    wk = a.groupby(['user_id', 'week']).agg(n=('r', 'size'), r=('r', 'sum'), i=('i', 'sum'))
    for f, threshold in [('n', 2), ('r', 0), ('i', 2)]:
        q = wk[f].groupby(level=0)
        feat[f + 'maxwk'] = q.max()
        feat[f + 'lastwk'] = q.first()
        feat[f + 'perwk'] = q.mean()
        feat[f + 'plus'] = (wk[f] > threshold).groupby(level=0).mean()
    for w in [7, 14, 28, 56]:
        b = a[a.ago < w].groupby('user_id')
        s = b.size()
        feat['cnt' + str(w)] = s
        for f in ['r', 'i', 'no']:
            feat[f + str(w)] = b[f].sum()
            feat[f + 'p' + str(w)] = (b[f].sum() + .5) / (s + 1)
        for f in ['n', 'positive', 'known']:
            feat[f + 'ev' + str(w)] = b[f].mean()
    feat['formerN'] = feat['cnt28'].sub(feat['cnt14'], fill_value=0)
    for f in ['i', 'r']:
        feat['former' + f] = feat[f + '28'].sub(feat[f + '14'], fill_value=0)
    df = df.join(pd.DataFrame(feat))
    # Propagate behavioral statistics on existing friendship edges.
    edges = pairs[pairs.friend.isin(u.index) & pairs.user.isin(df.index)]
    f_idx = df.index.get_indexer(edges.friend)
    idx = df.index.get_indexer(edges.user)
    n = len(df)
    adj = sparse.csr_matrix((np.ones(len(idx)), (idx, f_idx)), shape=(n, n))
    deg = np.asarray(adj.sum(1)).ravel()
    fx = {'fr_obs': deg, 'fr_pct': deg / (1 + df.friends), 'fr_in': np.asarray(adj.sum(0)).ravel()}
    for k in ['friends', 'female', 'age', 'signup', 'intinvited', 'n', 'rn', 'in', 'no14', 'i14', 'r14', 'weeks',
        'host', 'cnt14', 'tier', 'respond_mean', 'positive_mean', 'rrate', 'irate', 'rprop', 'iprop',
        'i_active']:
        if k not in df:
            continue
        x = df[k].to_numpy()
        total = adj @ np.nan_to_num(x)
        valid = adj @ np.isfinite(x).astype(float)
        fx['fr_' + k] = total / np.maximum(valid, 1)
        if k in ['n', 'rn', 'in', 'cnt14', 'i14', 'r14']:
            fx['fr_total' + k] = total
            fx['fr_n' + k] = adj @ (x > 0).astype(float)
            fx['fr_frac' + k] = fx['fr_n' + k] / (1 + deg)
    fx['fr_prop'] = (fx['fr_totalrn'] + 1) / (fx['fr_totaln'] + 5)
    fx['fr_prop14'] = (fx['fr_totalr14'] + 1) / (fx['fr_totalcnt14'] + 5)
    fx['fr_ignore'] = (fx['fr_totalin'] + 4) / (fx['fr_totaln'] + 5)
    fx['recentFr'] = adj @ (df.signup.to_numpy() < 14).astype(float)
    fx['soonFr'] = np.bincount(idx, weights=np.abs(df.signup.to_numpy()[idx] - df.signup.to_numpy()[f_idx]) < 1,
        minlength=n)
    df = df.join(pd.DataFrame(fx, index=df.index))
    # Empirical neighborhood preferences by location, with shrinkage for small groups.
    extra = {}
    for k, l in [('locale', u.locale), ('time', u.timezone), ('place', u.location),
        ('cohort', u.joinedAt.dt.floor('D')), ('tl', u.locale + u.timezone.astype(str))]:
        grp = df[['n', 'rn', 'in', 'weeks', 'friends', 'cnt14']].fillna(0).groupby(l).transform('sum')
        extra[k + '_yes'] = (grp.rn + 1) / (grp.n + 6)
        extra[k + '_inv'] = (grp['in'] + 4) / (grp.n + 6)
        extra[k + '_cnt'] = grp['in'] / (grp.weeks + 1)
        extra[k + '_rate'] = grp.cnt14 / (grp.n + 1)
    df = df.join(pd.DataFrame(extra))
    return df.astype('float32')


def dataset():
    d = data()
    log('RSVP preprocessed')
    att = d[3]
    batches = []
    for t in list(pd.date_range('2012-07-12', B.cut - 7 * D, freq='3D')) + [B.cut]:
        x = features(d, t)
        if t != B.cut:
            lab = att[(att.start_time > t) & (att.start_time <= t + 7 * D)].groupby('user_id')[['r', 'i']].sum()
            x = x.reindex(lab.index)
            x['lab'] = lab.r
            x['labI'] = lab.i
        else:
            x['lab'] = np.nan
            x['labI'] = np.nan
        x['daysago'] = float((B.cut - t) / D)
        x['id'] = x.index
        batches.append(x.reset_index(drop=True))
    df = pd.concat(batches, ignore_index=True)
    log('RSVP examples', df.shape)
    return df


def model(df, ignore=False):
    y = (df.labI > 2) * 1. if ignore else (df.lab > 0) * 1.
    tr = df.lab.notna()
    keys = df.loc[~tr, 'id'].to_numpy()
    raw = df.drop(columns=['lab', 'labI', 'daysago', 'id']).replace([np.inf, -np.inf], np.nan)
    feats = raw.fillna(-1)
    x, z, y = feats[tr], feats[~tr], y[tr]
    wt = df.daysago[tr].to_numpy()

    def monitor(name, p):
        if VALID:
            pp = pd.Series(p, index=keys)
            task = 'user-ignore' if ignore else 'user-repeat'
            q = pp.reindex(B.query(task).user).fillna(.2).values
            if not ignore:
                alt = 'user-attendance'
                qa = pp.reindex(B.query(alt).user).fillna(.2).values
                log(name, 'repeat', score(q, B.val(task)), 'all', score(qa, B.val(alt) > 0), 'mae',
                    score((qa > .5) * 1., B.val(alt), False), 'n', sum(qa > .5))
            else:
                log(name, 'ignore', score(q, B.val(task)))
        return p
    ps = []
    for j in range(10):
        w = np.exp(-wt / [200, 80, 900][j % 3])
        p = cat(x, y, z, [150, 200, 170][j % 3], [4, 5, 6][j % 3], .045, wt=w, rs=j, rsm=.4, l2_leaf_reg=6,
            random_strength=2, imp=16 if not j else 0)
        ps.append(p)
    ca = monitor('cat', np.mean(ps, axis=0))
    li = monitor('lgb',
        np.mean([light(x, y, z, 89, leaves=9, lr=.05, rs=j, min_data_in_leaf=100, feature_fraction=.35,
        bagging_fraction=.75, bagging_freq=1, lambda_l2=5) for j in range(6)], axis=0))
    ens = monitor('mix', .8 * ca + .2 * li)
    # Use nonoverlapping labels in each in-context dataset.
    pf = []
    shifts = df.daysago.unique()[:3]
    for j in range(6):
        sub = (df.daysago[tr].to_numpy() % 9 == shifts[j % 3] % 9)
        idx = np.where(sub)[0][-15500:]
        # Training rows precede the full database snapshot at the forecast date.
        ft = feats if j % 3 == 2 else raw
        pf.append(pfn(ft.iloc[idx], y.iloc[idx], ft[~tr], rs=j, est=3))
    fp = monitor('pfn', np.mean(pf, axis=0))
    w = .68 if ignore else .48
    ens = w * fp + (1 - w) * ens
    if ignore:
        # Invitation counts provide a denser learning signal than the
        # threshold event alone. Use both regression and an ordinal model.
        from scipy.special import expit
        count = []
        two = []
        for j in range(3):
            sub = df.daysago[tr].to_numpy() % 9 == shifts[j] % 9
            idx = np.where(sub)[0][-15500:]
            invites = df.labI.iloc[idx].to_numpy()
            count.append(pfn(raw.iloc[idx], np.log1p(invites), raw[~tr], rs=j, est=3, cl=False, out='mean'))
            two.append(pfn(raw.iloc[idx], (invites >= 2) * 1., raw[~tr], rs=j, est=3))
        count = monitor('expected log invites', np.mean(count, axis=0))
        two = monitor('ordinal', np.mean(two, axis=0))
        ens = .51 * expit(4.5 * (count - 1.30)) + .21 * two**1.55 + .28 * ens
    monitor('final', ens)
    return pd.Series(ens, index=keys)


def main():
    df = dataset()
    p = model(df)

    def select(p, task):
        return p.reindex(B.query(task).user).fillna(.18).values
    B.put('user-attendance', (select(p, 'user-attendance') > .5) * 1., False)
    B.put('user-repeat', select(p, 'user-repeat'))
    B.put('user-ignore', select(model(df, True), 'user-ignore'))


if __name__ == '__main__':
    main()
