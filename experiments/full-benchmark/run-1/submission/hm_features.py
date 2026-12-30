"""Retail demand snapshots and customer-level return features."""
from common import *
from types import SimpleNamespace
B = Bench('hm')
D0 = pd.Timestamp('2019-09-07')
DAY = pd.Timedelta(1, 'D')
UID = 'customer_id'
PID = 'article_id'


def day(t):
    return int((t - D0) / DAY)


def load():
    a = SimpleNamespace()
    u = B.read('customer').sort_values(UID).set_index(UID)
    p = B.read('article').sort_values(PID).set_index(PID)
    trans = B.read('transactions', timecol='t_dat').sort_values(['t_dat', UID, PID])
    a.u = trans[UID].to_numpy(dtype='int32')
    a.p = trans[PID].to_numpy(dtype='int32')
    a.t = (trans.t_dat - D0).dt.days.to_numpy(dtype='int32')
    a.net = trans.sales_channel_id.to_numpy(dtype='int8') - 1
    a.price = trans.price.to_numpy(dtype='float32') * 1000
    a.nu = len(u)
    a.np = len(p)
    a.zip = pd.factorize(u.postal_code)[0].astype('int32')
    u['zipn'] = u.groupby('postal_code')[UID].transform('size') if UID in u else u.postal_code.map(u.postal_code.value_counts())
    u['zipage'] = u.groupby('postal_code').age.transform('mean')
    u['zipact'] = u.Active.fillna(0).groupby(u.postal_code).transform('mean')
    u['member'] = (u.club_member_status == 'ACTIVE') * 1.
    u['club'] = pd.factorize(u.club_member_status)[0]
    u['news'] = pd.factorize(u.fashion_news_frequency)[0]
    a.user = {k: u[k].fillna(-1).to_numpy(np.float32) for k in ['Active', 'FN', 'age', 'member', 'club', 'news',
        'zipn', 'zipage', 'zipact']}
    a.product = {k: p[k].fillna(-1).to_numpy(np.float32) for k in ['product_code', 'product_type_no',
        'graphical_appearance_no', 'colour_group_code', 'perceived_colour_value_id',
        'perceived_colour_master_id', 'department_no', 'index_group_no', 'section_no', 'garment_group_no']}
    a.product.update({k: pd.factorize(p[k])[0] for k in ['index_code', 'product_group_name', 'product_type_name',
        'section_name']})
    a.product['prodnameN'] = p.prod_name.map(p.prod_name.value_counts()).fillna(0).to_numpy()
    a.product['descLen'] = p.detail_desc.str.len().fillna(0).to_numpy()
    a.product['nameLen'] = p.prod_name.str.len().fillna(0).to_numpy()
    for key, regex in [('basic', 'basic|everyday|cotton|regular|slim fit'), ('pack', 'pack|[2-9]p'),
        ('warm', 'sweat|knit|hood|wool|fleece|lined|padded|warm|long sleeve'),
        ('summer', 'short|summer|beach|swim|bikini|sleeveless|linen'), ('baby', 'baby|kid|girl|boy|junior'),
        ('sale', 'sale|outlet|clearance')]:
        a.product[key] = (p.prod_name.fillna('') + ' ' + p.detail_desc.fillna('')).str.lower().str.contains(regex).to_numpy().astype('int8')
    a.groups = {k: pd.factorize(p[col])[0].astype('int32') + 1 for k,
        col in [('prod', 'product_code'), ('kind', 'product_type_no'), ('dept', 'department_no'),
        ('section', 'section_no'), ('colour', 'colour_group_code'), ('index', 'index_group_no'),
        ('name', 'prod_name')]}
    a.uorder = np.argsort(a.u, kind='stable').astype('int32')
    # Number of purchases in a shopping day, and repeat lines for same SKU
    a.basket = np.zeros(len(trans), dtype='int32')
    for k in ['basket', 'copies']:
        start = (a.u != np.roll(a.u, 1)) | (a.t != np.roll(a.t, 1))
        if k == 'copies':
            start |= (a.p != np.roll(a.p, 1))
        start[0] = True
        diff = np.diff(np.r_[np.flatnonzero(start), len(trans)])
        setattr(a, k, np.repeat(diff.astype('int32'), diff))
    log('hm loaded')
    return a


def count(ix, n, w=None):
    return np.bincount(ix, weights=w, minlength=n).astype(np.float32)


def panel(a):
    n = a.np
    nd = day(B.cut) + 1
    pair = a.t * n + a.p
    mat = lambda w: count(pair, n * nd, w).reshape(nd, n)
    prices = mat(a.price)
    units = mat(None)
    nnet = mat(a.net)
    net = mat(a.price * a.net)
    mx = np.zeros(nd * n, np.float32)
    np.maximum.at(mx, pair, a.price)
    mx = mx.reshape(nd, n)
    # All these arrays are indexed by day and product, never by query.
    active = units > 0
    values = {'sold': prices, 'n': units, 'net': net, 'online': nnet, 'days': active, 'offline': prices - net,
        'stores': units - nnet}
    age = a.user['age'][a.u]
    for k, w in [('age', np.where(age < 0, 34., age)), ('young', age < 25),
        ('member', a.user['Active'][a.u] > 0), ('repeat', a.copies > 1), ('size', a.basket)]:
        values[k] = mat(w)
    # Prefix sums indexed by inclusive last date, with an extra row for start.
    cum = {}
    for k, v in values.items():
        cum[k] = np.zeros((nd + 1, n), np.float64 if k in ['sold', 'net', 'offline'] else np.float32)
        np.cumsum(v, axis=0, out=cum[k][1:])
    return prices, units, nnet, mx, cum


def articles(t, a, panel):
    dt = D0 + t * DAY
    n = a.np
    sales, units, nnet, mx, cum = panel
    f = {**a.product}

    def window(k, w, back=0):
        c = cum[k]
        end = max(t + 1 - back, 0)
        return (c[end] - c[max(end - w, 0)]).astype('float32')

    def put(k, z):
        f[k] = z
        return z
    countall = window('n', 10000)
    priceMax = mx[:t + 1].max(axis=0)
    f['maxprice'] = priceMax
    f['max30'] = mx[max(0, t - 29):t + 1].max(axis=0)
    for q, k in [('n', units), ('web', nnet), ('store', units - nnet)]:
        # Last, first and current selling streaks by channel.
        z = k[:t + 1] > 0
        first = np.where(z.any(0), t - z.argmax(0), -1)
        last = np.where(first < 0, -1, z[::-1].argmax(0))
        f[q + 'last'] = last
        f[q + 'first'] = first
        f[q + 'span'] = first - last
        f[q + 'streak'] = np.where(last == 0, (~z[::-1]).argmax(0), 0)
    f['allN'] = countall
    f['allSold'] = window('sold', 10000)
    f['globalMeanPrice'] = f['allSold'] / countall.clip(1)
    f['webProp'] = window('online', 10000) / countall.clip(1)
    f['allActive'] = window('days', 10000)
    f['freq'] = f['allActive'] / (f['nfirst'] + 1).clip(1)
    f['daily'] = countall / (f['nfirst'] + 1).clip(1)
    for w in [1, 2, 3, 4, 5, 7, 10, 14, 21, 28, 42, 63, 91, 182]:
        sw = put('sold' + str(w), window('sold', w))
        nw = put('n' + str(w), window('n', w))
        price = sw / nw.clip(1)
        if w in [1, 2, 3, 7, 14, 28, 63, 182]:
            f['price' + str(w)] = price
            f['relative' + str(w)] = price / priceMax.clip(.1)
            web = put('web' + str(w), window('online', w))
            f['store' + str(w)] = nw - web
            f['webPct' + str(w)] = web / nw.clip(1)
            f['net' + str(w)] = window('net', w)
            f['off' + str(w)] = window('offline', w)
        if w >= 3:
            dn = put('days' + str(w), window('days', w))
            f['density' + str(w)] = nw / dn.clip(1)
            f['pace' + str(w)] = nw / (f['nfirst'] + 1).clip(1, w)
            f['globalShare' + str(w)] = sw / (sw.sum() + 1.) * 1e4
        if w in [3, 7, 14, 28, 91]:
            for k in ['age', 'young', 'member', 'repeat', 'size']:
                f[k + str(w)] = window(k, w) / nw.clip(1)
            mat = units[max(0, t + 1 - w):t + 1]
            f['sd' + str(w)] = mat.std(0)
            f['cv' + str(w)] = mat.std(0) / (mat.mean(0) + .1)
            f['peak' + str(w)] = mat.max(0)
    for j in range(1, 14):
        f['lag' + str(j)] = units[t - j]
        if j <= 7:
            f['weblag' + str(j)] = nnet[t - j]
            f['plag' + str(j)] = sales[t - j] / units[t - j].clip(1)
    for i in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 36, 51]:
        sw = put('sW' + str(i), window('sold', 7, i * 7))
        nw = put('nW' + str(i), window('n', 7, i * 7))
        f['pW' + str(i)] = sw / nw.clip(1)
        if i <= 4:
            f['netW' + str(i)] = window('online', 7, i * 7)
            f['dW' + str(i)] = window('days', 7, i * 7)
    for j in [1, 2, 3, 7, 14]:
        past = window('n', j, j)
        sn = f['n' + str(j)]
        f['diff' + str(j)] = sn - past
        f['change' + str(j)] = (sn + .5) / (past + .5)
        oldprice = window('sold', j, j) / past.clip(1)
        f['priceVS' + str(j)] = (f['price' + str(j)] + 1) / (oldprice + 1)
        for k in ['online', 'stores']:
            f[k + 'change' + str(j)] = (window(k, j) + .5) / (window(k, j, j) + .5)
    for i, j in [(1, 3), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (3, 14), (7, 14), (7, 28), (14, 28), (7, 91),
        (7, 182)]:
        f[f'growth{i}_{j}'] = (f['n' + str(i)] + .5) / (f['n' + str(j)] + .5 * j / i)
        if i not in (4, 5) and j != 91:
            f[f'webgrowth{i}_{j}'] = (f['web' + str(i)] + .5) / (f['web' + str(j)] + .5 * j / i)
            f[f'othergrowth{i}_{j}'] = (f['store' + str(i)] + .5) / (f['store' + str(j)] + .5 * j / i)
    for w in [2, 4, 9, 20]:
        m = min(t + 1, w * 4)
        weights = np.exp(-np.arange(m) / w)[::-1].astype(np.float32)
        for k, mat in [('n', units), ('s', sales), ('net', nnet)]:
            f['ew' + k + str(w)] = (weights @ mat[t + 1 - m:t + 1]) / weights.sum() * 7
    # Product family and broader demand signals, including sales spillover,
    # seasonality, category trend, channel migration and pace versus peers.
    for name, g in a.groups.items():
        def grp(arr):
            return count(g, int(g.max()) + 1, arr)[g]
        n7 = f['n7']
        sold = f['sold7']
        pn = grp(n7)
        pv = grp(sold)
        nn = grp(n7 > 0)
        f[name + 'count'] = grp(np.ones(n))
        f[name + 'active'] = nn
        f[name + 'new'] = grp((f['nfirst'] >= 0) & (f['nfirst'] <= 14))
        f[name + 'activeFrac'] = nn / f[name + 'count']
        f[name + 'sales'] = pv
        f[name + 'mean'] = pv / nn.clip(1)
        f[name + 'share'] = sold / (pv + 1)
        f[name + 'price'] = pv / pn.clip(1)
        f[name + 'priceindex'] = f['price7'] / (f[name + 'price'] + 1)
        f[name + 'trend'] = (pn + 1) / (grp(f['nW1']) + 1)
        f[name + 'trend3'] = (grp(f['n3']) + 1) / (pn + 2)
        f[name + 'growth'] = (pn + 1) / (grp(f['n28']) + 4)
        f[name + 'long'] = (pv + 1) / (grp(f['sold91']) + 13)
        f[name + 'web'] = grp(f['web7']) / (pn + 1)
        if name in ['prod', 'name']:
            for k in ['n1', 'n3', 'n7', 'n14', 'n28', 'n91', 'n182', 'sold7', 'nW1', 'nW2', 'allN', 'web7']:
                f[name + 'other' + k] = grp(f[k]) - f[k]
    f['week'] = np.full(n, t // 7)
    f['month'] = np.full(n, dt.month)
    f['dom'] = np.full(n, dt.day)
    f['pay'] = np.full(n, 18 <= dt.day <= 24)
    f['sum7'] = np.full(n, f['sold7'].sum())
    f['sum3'] = np.full(n, f['sold3'].sum())
    f['sum14trend'] = np.full(n, f['sold7'].sum() / f['sold14'].sum())
    f['shareMarket'] = np.full(n, f['web7'].sum() / f['n7'].sum())
    return f


def customers(t, a, items):
    # Summaries over customers, baskets, and weeks in their histories.
    h = np.searchsorted(a.t, t, side='right')
    lo = np.searchsorted(a.t, t - 7, side='right')
    recent = count(a.u[lo:h], a.nu)
    order = a.uorder[a.uorder < h]
    order = order[recent[a.u[order]] > 0]
    key = a.u[order]
    tt = t - a.t[order]
    pr = a.price[order]
    on = a.net[order]
    prod = a.p[order]
    start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    end = np.r_[start[1:], len(key)] - 1
    n = (end - start + 1).astype('float32')
    ids = key[start]

    def add(v):
        return np.add.reduceat(v, start, dtype='float32')

    def avg(v):
        return add(v) / n

    def high(v):
        return np.maximum.reduceat(v, start)

    def low(v):
        return np.minimum.reduceat(v, start)

    def changes(v):
        d = v != np.roll(v, 1)
        d[start] = True
        return d

    def unique(v):
        return count(np.searchsorted(ids, np.unique(key.astype('int64') * (1 << 32) + v) // (1 << 32)), len(ids))
    daystart = changes(tt)
    dn = add(daystart)
    net = avg(on)
    week = tt // 7
    weekstart = changes(week)
    wn = add(weekstart)
    last = tt[end]
    first = tt[start]
    span = first - last
    f = {k: v[ids] for k, v in a.user.items()}
    spend = add(pr)
    f.update(n=n, days=dn, weeks=wn, perweek=n / wn, perday=n / dn, dpw=dn / wn, span=span, last=last,
        first=first, online=net, n_net=net * n, offline=(1 - net) * n, multi=high(on) - low(on), spend=spend,
        avg=spend / n, pershop=spend / dn, spendWeek=spend / wn, dayrate=dn / (first + 7), rate=n / (first + 7),
        weekly=wn / (first / 7 + 1), speed=wn / (span / 7 + 1), runs=add(changes(on)), runfreq=avg(changes(on)))
    gap = np.roll(tt, 1) - tt
    gap[start] = 0
    daypos = np.flatnonzero(daystart)
    dgap = gap[daypos]
    which = dn.astype(int).cumsum() - 1
    for k in [1, 2, 3, 5, 10, 20]:
        back = daypos[(which - k).clip(0)]
        f['prior' + str(k)] = np.where(dn > k, tt[back], -1)
        f['gap' + str(k)] = np.where(dn > k, tt[back] - last, -1)
        if k <= 3:
            f['previousChannel' + str(k)] = np.where(dn > k, on[back], -1)
    f['maxgap'] = high(gap)
    f['gapMean'] = span / (dn - 1).clip(1)
    f['gapSD'] = np.sqrt((add(gap.astype('float32')**2) / dn - (span / dn)**2).clip(0))
    f['gapw'] = avg((gap == 7) | (gap == 14))
    f['split'] = add(daystart & (gap <= 2) & (gap > 0))
    f['relshop'] = last / (1 + f['gapMean'])
    f['consistency'] = f['gapSD'] / (1 + f['gapMean'])
    f['corr'] = dn * last / (span + 7)
    f['lastN'] = a.basket[order[end]]
    for w in [1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 56, 91, 182, 270]:
        use = tt < w
        p = str(w)
        nw = f['n' + p] = add(use)
        nd = f['d' + p] = add(use & daystart)
        nweb = f['web' + p] = add(use * on)
        f['local' + p] = nw - nweb
        f['share' + p] = nweb / nw.clip(1)
        f['value' + p] = add(use * pr)
        f['mean' + p] = f['value' + p] / nw.clip(1)
        if w >= 7:
            f['perday' + p] = nw / nd
            f['intensity' + p] = nw / (first + 2).clip(2, w + 1)
            f['habit' + p] = nd / (first + 2).clip(2, w + 1)
            f['dw' + p] = add(use & weekstart)
            f['act' + p] = f['dw' + p] / (np.minimum(first // 7 + 1, (w + 6) // 7))
            f['new' + p] = nw / n
            f['prev' + p] = add((tt >= w) & (tt < 2 * w))
            f['diff' + p] = (nw + 1) / (f['prev' + p] + 1)
    for w in [3, 9, 21, 42, 91, 182]:
        ker = np.exp(-tt.astype(np.float32) / w)
        f['en' + str(w)] = add(ker)
        f['ed' + str(w)] = add(ker * daystart)
        f['ew' + str(w)] = add(ker * weekstart)
        f['es' + str(w)] = add(ker * pr)
        f['ewnet' + str(w)] = add(ker * on)
        f['ewstore' + str(w)] = add(ker * (1 - on))
        f['daysnorm' + str(w)] = f['ed' + str(w)] / (1 - np.exp(-(first + 4) / w))
    for k in range(1, 9):
        prev = week == k
        f['week' + str(k)] = add(prev)
        f['wkactive' + str(k)] = add(prev & daystart)
    f['streak2'] = add((week >= 1) & (week <= 4) & weekstart)
    f['streak6'] = add((week >= 1) & (week <= 8) & weekstart)
    f['streak3'] = ((f['week1'] > 0) & (f['week2'] > 0) & (f['week3'] > 0))
    f['nBefore'] = n - f['n7']
    f['dBefore'] = dn - f['d7']
    f['lastbefore'] = low(np.where(tt >= 7, tt, 999))
    f['nBeforeRate'] = f['nBefore'] / first.clip(7)
    f['daysBeforeRate'] = f['dBefore'] / first.clip(7)
    f['wkBeforeRate'] = (wn - 1) / first.clip(7)
    f['avgBefore'] = (spend - f['value7']) / f['nBefore'].clip(1)
    f['basketBefore'] = (spend - f['value7']) / f['dBefore'].clip(1)
    f['recency'] = f['lastbefore'] * f['daysBeforeRate']
    f['nNew'] = f['n7'] / n
    f['agoStore'] = low(np.where(on == 0, tt, 999))
    f['agoNet'] = low(np.where(on == 1, tt, 999))
    f['weekend'] = avg((tt % 7 == 1) | (tt % 7 == 2))
    f['wkndShare'] = add(((tt % 7 == 1) | (tt % 7 == 2)) & daystart) / dn
    f['lastCh'] = on[end]
    f['sameDayFreq'] = add((tt % 7 == last[np.repeat(np.arange(len(n)), n.astype(int))] % 7) & daystart) / dn
    # Mix, channel, price, assortment width, sale items and repeat buying.
    m = tt < 7
    ri = order[m]
    ro = prod[m]
    st = np.r_[0, np.flatnonzero(key[m][1:] != key[m][:-1]) + 1]

    def rsum(v):
        return np.add.reduceat(v, st, dtype='float32')
    rn = f['n7']
    for k, v in [('price', pr), ('copies', a.copies[order]), ('basket', a.basket[order]),
        ('discount', pr / items['maxprice'][prod].clip(.01)), ('norm', pr / items['price7'][prod].clip(1))]:
        if k != 'norm':
            f[k + 'min'] = low(v)
            f[k + 'max'] = high(v)
            f[k + 'mean'] = avg(v)
            f[k + 'std'] = np.sqrt((avg(v.astype(np.float32)**2) - avg(v)**2).clip(0))
        f[k + 'max7'] = np.maximum.reduceat(v[m], st)
        f[k + 'min7'] = np.minimum.reduceat(v[m], st)
        f[k + 'avg7'] = rsum(v[m]) / rn
    f['duplicate'] = avg(a.copies[order] > 1)
    f['dup7'] = rsum(a.copies[ri] > 1) / rn
    f['samePrice'] = avg(changes(pr))
    for k, raw in [('article', np.arange(a.np)), *a.groups.items()]:
        v = raw[prod]
        f[k + 'N'] = unique(v)
        f[k + 'Rate'] = f[k + 'N'] / n
        f[k + '7'] = count(np.searchsorted(ids,
            np.unique(key[m].astype('int64') * (1 << 32) + v[m]) // (1 << 32)), len(ids))
        f[k + '7Rate'] = f[k + '7'] / rn
        if k in ['article', 'prod', 'kind', 'index']:
            pre = key[~m].astype(np.int64) * (1 << 32) + v[~m]
            post = key[m].astype(np.int64) * (1 << 32) + v[m]
            f[k + 'overlap'] = rsum(np.isin(post, pre, kind='sort')) / rn
    for k in ['nfirst', 'n7', 'n91', 'n28', 'webPct7', 'webPct28', 'price7', 'relative7', 'sold7', 'repeat7',
        'young7', 'age7', 'maxprice', 'days7', 'nW1', 'growth3_7', 'change7', 'webProp', 'onlinechange7',
        'prodshare', 'prodothern7', 'sectiontrend', 'kindtrend', 'prodcount', 'globalMeanPrice', 'basic',
        'pack', 'namecount', 'descLen', 'product_code', 'index_group_no']:
        v = items[k][ro]
        f['prod_' + k] = rsum(v) / rn
        if k in ['nfirst', 'n7', 'age7', 'sold7', 'repeat7', 'relative7', 'product_code', 'price7']:
            f['pmax_' + k] = np.maximum.reduceat(v, st)
            f['pmin_' + k] = np.minimum.reduceat(v, st)
    for k in range(1, 6):
        v = (a.product['index_group_no'][prod] == k)
        f['section' + str(k)] = avg(v)
        f['section7_' + str(k)] = rsum(v[m]) / rn
    f['ageDiff'] = f['age'] - f['prod_age7']
    f['relPrice'] = f['priceavg7'] / (f['prod_price7'] + .01)
    f['ageYear'] = np.abs(f['ageDiff'])
    f['week'] = np.full(len(ids), t // 7)
    f['totals'] = np.full(len(ids), h - lo)
    return ids, f


def generate():
    root = WORK / 'hm_feat'
    root.mkdir(exist_ok=True, parents=True)
    stamps = sorted(pd.to_datetime(B.train('user-churn').timestamp.unique()))[-44:] + [B.cut]
    files = [(root /f'{i}_users.parquet', root /f'{i}_items.parquet') for i in range(len(stamps))]
    a = load()
    pan = panel(a)
    log('hm panel')
    for (uf, pf), ts in zip(files, stamps):
        t = day(ts)
        items = articles(t, a, pan)
        ids, f = customers(t, a, items)
        # For training, discard most long-dead SKUs. Keep whole catalog for inference.
        sel = np.ones(a.np,
            bool) if ts == B.cut else (items['n63'] > 0) | (np.random.default_rng(t).random(a.np) < .026)
        for path, ix, x in [(pf, np.flatnonzero(sel), {k: v[sel] for k, v in items.items()}), (uf, ids, f)]:
            data = pl.DataFrame({k: np.asarray(v, dtype='float32') for k,
                v in x.items()}).with_columns(Id=pl.Series(ix))
            data.write_parquet(path, compression_level=1)
            del data
        log(ts.date(), uf.name, len(ids), len(f), sel.sum(), len(items))
        del items, f, x
    return stamps, files
