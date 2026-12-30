"""Stack Exchange features. The two sides of the graph share an as-of snapshot.
History includes both contributions and the ongoing response to a user's work.
"""
from common import *
from types import SimpleNamespace
import re

B = Bench('stack')
DAY = pd.Timedelta(1, 'D')
ORIGIN = pd.Timestamp('2008-01-01')
C = pl.col


def days(x):
    return np.asarray((x - ORIGIN) / DAY, dtype=np.float64)


def arr(x):
    return np.asarray(x.fillna(-1), dtype=np.int32)


def static(table):
    return {k: np.asarray(v, dtype=np.float32) for k, v in table.items()}


def dates(x):
    z = x.dt
    return {'dow': z.dayofweek, 'hour': z.hour, 'weekend': z.dayofweek >= 5, 'month': z.month}


def load():
    a = SimpleNamespace()
    u = B.read('users', timecol='CreationDate').sort_values('Id').reset_index(drop=True)
    a.nu = len(u)
    assert (u.Id == np.arange(len(u))).all()
    a.ut = days(u.CreationDate)
    age = arr(u.AccountId)
    # Approximate network experience from the envelope of global signup ids
    # among historical new users (no query statistics).
    approx = pd.Series(age).rolling(1200, min_periods=5).quantile(.985).cummax().fillna(0).to_numpy()
    network = a.ut - a.ut[np.minimum(np.arange(a.nu), np.searchsorted(approx, age))]
    nm = u.DisplayName.fillna('')
    loc = u.Location.fillna('')
    bio = u.AboutMe.fillna('')
    url = u.WebsiteUrl.fillna('')
    uz = dict(account=age, account_ratio=age / (1 + approx), account_diff=approx - age, net_age=network,
        namelen=nm.str.len(), location=loc.str.len(), biolen=bio.str.len(), url=url.str.len(),
        hasspace=nm.str.contains(' '), defaultname=nm.str.match(r'^user\d+$'), digits=nm.str.count(r'\d'),
        capitals=nm.str.count('[A-Z]'), aboutlink=bio.str.count('http'),
        aboutacademic=bio.str.lower().str.contains(r'professor|lecturer|ph\.?d\b|doctoral|research|university|statistic|student|graduate|scientist'), github=url.str.contains('github'), profile=(bio.str.len() > 0).astype(int) + (loc.str.len() > 0).astype(int) + (url.str.len() > 0).astype(int), **dates(u.CreationDate))
    a.users = static(uz)
    # Extract shallow language, length, formatting and topical features.
    raw = B.scan('posts', 'CreationDate').sort('Id').with_columns(C('Title').fill_null(''),
        C('Tags').fill_null(''), C('Body').fill_null('')).collect()
    p = raw.drop('Body').to_pandas()
    a.nr = len(p)
    assert (p.Id == np.arange(len(p))).all()
    a.pt = days(p.CreationDate)
    a.po = arr(p.OwnerUserId)
    a.typ = arr(p.PostTypeId)
    a.parent = arr(p.ParentId)
    a.parent[a.parent >= a.nr] = -1
    a.qid = np.where(a.parent < 0, np.arange(len(p)), a.parent)
    tb = C('Title')
    bb = C('Body')
    tg = C('Tags')
    ptxt = raw.select(len=bb.str.len_chars(), words=bb.str.count_matches(' '),
        code=bb.str.count_matches('<code>'), math=bb.str.count_matches(r'\$'),
        paragraph=bb.str.count_matches('<p>'), link=bb.str.count_matches('http'),
        image=bb.str.count_matches('<img'), qu=bb.str.count_matches(r'\?'), digits=bb.str.count_matches(r'\d'),
        caps=bb.str.count_matches(r'[A-Z]'), title=tb.str.len_chars(), titlewords=tb.str.count_matches(' '),
        titlemath=tb.str.count_matches(r'\$'), tq=tb.str.count_matches(r'\?'),
        titlecap=tb.str.count_matches('[A-Z]'), titlenum=tb.str.count_matches('[0-9]'),
        ntags=tg.str.count_matches('<'), taglength=tg.str.len_chars(),
        v4=(C('ContentLicense') == 'CC BY-SA 4.0'), firstperson=tb.str.contains(r'\bI\b|\bmy\b'),
        how=tb.str.contains('(?i)^how'), why=tb.str.contains('(?i)^why'), what=tb.str.contains('(?i)^what'),
        diff=tb.str.contains('(?i)difference|vs|versus|compare'),
        formal=tb.str.contains('(?i)proof|show|derive|theorem|intuition|meaning|explanation|example|explain'),
        intro=bb.str.contains('(?i)beginner|new to|starting|student|thank|sorry|in advance')).to_pandas()
    a.posts = static({**{k: ptxt[k] for k in ptxt}, **dates(p.CreationDate)})
    tags = p.Tags
    for k in ['r', 'machine-learning', 'regression', 'probability', 'distributions', 'hypothesis-testing',
        'bayesian', 'self-study', 'time-series', 'neural-networks', 'classification', 'normal-distribution',
        'python', 'correlation', 'logistic', 'anova', 'mathematical-statistics', 'mixed-model',
        'statistical-significance', 'spss', 'confidence-interval', 'cross-validation', 'p-value']:
        a.posts['tag_' + k] = tags.str.contains('<' + k + '>', regex=False).to_numpy().astype('float32')
    tg = tags.str.findall('<(.*?)>').explode().dropna()
    a.tagPost = tg.index.to_numpy()
    a.tag = pd.factorize(tg)[0]
    a.ntags = int(a.tag.max() + 1)
    # History of edits and closure events.
    his = B.scan('postHistory', 'CreationDate').select('Id', 'PostId', 'UserId', 'PostHistoryTypeId',
        'CreationDate', C('Text').str.len_chars().alias('length'),
        pl.when(C('PostHistoryTypeId').is_in([1, 4, 7, 3, 6,
        9])).then(C('Text')).alias('head')).sort('CreationDate', 'Id').collect().to_pandas()
    a.ht = days(his.CreationDate)
    a.hu = arr(his.UserId)
    a.hp = arr(his.PostId)
    a.hp[a.hp >= a.nr] = -1
    a.hk = arr(his.PostHistoryTypeId)
    a.hlen = arr(his.length)
    for key, types in [('Title', [1, 4, 7]), ('Tags', [3, 6, 9])]:
        rows = np.flatnonzero(np.isin(a.hk, types) & (a.hp >= 0))
        changed = (his['head'].fillna('').to_numpy()[rows] != p[key].to_numpy()[a.hp[rows]])
        setattr(a, 'rev' + key, (rows, changed))
    a.howner = a.po[a.hp]
    a.howner[a.hp < 0] = -1
    del raw, his, ptxt, u
    c = B.scan('comments', 'CreationDate').select('PostId', 'UserId', 'CreationDate',
        C('Text').str.len_chars().alias('length'),
        C('Text').str.starts_with('@').alias('mention')).sort('CreationDate', 'PostId',
        'UserId').collect().to_pandas()
    a.ct = days(c.CreationDate)
    a.cp = arr(c.PostId)
    a.cp[a.cp >= a.nr] = -1
    a.cu = arr(c.UserId)
    a.clen = arr(c.length)
    a.at = arr(c.mention)
    a.cowner = a.po[a.cp]
    a.cowner[a.cp < 0] = -1
    v = B.read('votes', timecol='CreationDate').sort_values(['CreationDate', 'Id'])
    a.vt = days(v.CreationDate)
    a.vp = arr(v.PostId)
    a.vtype = arr(v.VoteTypeId)
    a.vu = arr(v.UserId)
    a.vu[a.vu >= a.nu] = -1
    a.vp[a.vp >= a.nr] = -1
    a.vowner = a.po[a.vp]
    a.vowner[a.vp < 0] = -1
    b = B.read('badges', timecol='Date').sort_values(['Date', 'Id'])
    a.bt = days(b.Date)
    a.bu = arr(b.UserId)
    a.bk = arr(b.Class)
    a.bn = b.Name.values
    l = B.read('postLinks', timecol='CreationDate').sort_values('CreationDate')
    a.lt = days(l.CreationDate)
    a.lp = arr(l.PostId)
    a.lto = arr(l.RelatedPostId)
    # Build single time lines of active contributions and of public feedback.
    a.atime = np.concatenate([a.pt, a.ct, a.vt[a.vu >= 0]])
    a.au = np.concatenate([a.po, a.cu, a.vu[a.vu >= 0]])
    a.ak = np.concatenate([a.typ, np.full(len(a.ct), 10), np.full((a.vu >= 0).sum(), 20)])
    order = a.atime.argsort(kind='stable')
    a.atime = a.atime[order]
    a.au = a.au[order]
    a.ak = a.ak[order]
    for k in ('po', 'cu', 'hu', 'bu', 'au', 'vowner', 'cowner', 'howner'):
        v = getattr(a, k)
        v[v >= a.nu] = -1
    for k in ('lp', 'lto', 'parent'):
        v = getattr(a, k)
        v[v >= a.nr] = -1
    return a


class Groups:

    def __init__(self, n):
        self.n = n

    def count(self, key, w=None):
        # Negative keys indicate a missing foreign key and are dropped.
        return np.bincount(key + 1, weights=w, minlength=self.n + 1)[1:self.n + 1].astype(np.float32)

    def maximum(self, key, v, d=-1):
        x = np.full(self.n + 1, d, np.float32)
        np.maximum.at(x, key, v)
        return x[:-1]

    def minimum(self, key, v, d=1e6):
        x = np.full(self.n + 1, d, np.float32)
        np.minimum.at(x, key, v)
        x[x == d] = -1
        return x[:-1]

    def mean(self, key, v):
        return self.count(key, v) / self.count(key).clip(1)

    def uniq(self, key, v):
        # Count groups after sorting distinct pairs.
        z = key.astype('int64') * (1 << 32) + np.asarray(v, dtype='uint32')
        k = np.unique(z) // (1 << 32)
        return self.count(k)

    def times(self, out, prefix, key, lag, period=(), long=False, decay=()):
        n = self.count(key)
        out[prefix + 'N'] = n
        ago = self.minimum(key, lag)
        out[prefix + 'Ago'] = ago
        for w in period:
            out[prefix + str(w)] = self.count(key[lag < w])
        for w in decay:
            out[prefix + 'Exp' + str(w)] = self.count(key, np.exp(-lag / w))
        if long:
            oldest = self.maximum(key, lag)
            days = self.uniq(key, np.floor(lag))
            weeks = self.uniq(key, np.floor(lag / 7))
            sig = self.mean(key, lag)
            out.update({prefix + k: v for k,
                v in dict(First=oldest, Mean=sig, Std=np.sqrt(np.maximum(0, self.mean(key, lag**2) - sig**2)),
                Span=oldest - ago, Days=days, Weeks=weeks, PerDay=n / days.clip(1), PerWeek=n / weeks.clip(1),
                Rate=(days + .5) / (7 + oldest), Stability=(oldest - ago) / n.clip(1),
                Silent=ago * (days + 1) / (oldest - ago + 8)).items()})
        return n


def snapshot(a, t):
    t = float((t - ORIGIN) / DAY)
    r = Groups(a.nr)
    u = Groups(a.nu)
    po = a.po
    typ = a.typ
    live = a.pt <= t
    q = live & (typ == 1)
    ans = live & (typ == 2)
    pp = np.flatnonzero(live)
    ag = (t - a.pt).astype('float32')
    userage = (t - a.ut).astype('float32')
    us = a.users.copy()
    us['accountAge'] = userage
    pt = a.posts.copy()
    pt['age'] = ag
    vh = (a.vt <= t) & (a.vp >= 0) & live[a.vp]
    ch = (a.ct <= t) & (a.cp >= 0)
    bh = a.bt <= t
    hh = (a.ht <= t) & (a.hp >= 0)
    lh = a.lt <= t
    up = vh & (a.vtype == 2)
    down = vh & (a.vtype == 3)
    accept = vh & (a.vtype == 1)
    fav = vh & (a.vtype == 5)
    # Vote dynamics on a post and over its thread, at multiple time scales.
    uv = a.vp[up]
    agevote = t - a.vt[up]
    v = r.times(pt, 'up', uv, agevote, [2, 7, 14, 30, 60, 91, 182, 273, 365, 730], True, [14, 70, 200, 600])
    for key, mask in [('accept', accept), ('down', down), ('fav', fav), ('bounty', vh & (a.vtype == 8)),
        ('protect', vh & (a.vtype == 15)), ('wiki', vh & (a.vtype == 16))]:
        r.times(pt, key, a.vp[mask], t - a.vt[mask], [91, 365] if key in ['down', 'fav'] else [])
    score = v - pt['downN']
    pt['votescore'] = score
    for width in [1, 7, 30, 91]:
        pt['early' + str(width)] = r.count(uv[(a.vt[up] - a.pt[uv]) < width])
    for width in [7, 30, 91, 365]:
        pt['prev' + str(width)] = r.count(uv[(agevote >= width) & (agevote < 2 * width)])
        pt['postRate' + str(width)] = pt['up' + str(width)] / (np.minimum(ag.clip(0), width) + 2)
    pt['late'] = v - pt['early7']
    pt['oldUp'] = v - pt['up365']
    pt['yearRate'] = (v - pt['early30']) / (ag - 20).clip(1)
    pt['votePerDay'] = (v + .2) / (ag + 6).clip(1)
    pt['decay'] = pt['upExp200'] / (v + 1)
    # activity in answers
    for key, mask in [('otherup', up & (a.parent[a.vp] >= 0)), ('allup', up),
        ('otherdown', down & (a.parent[a.vp] >= 0)), ('accepted', accept)]:
        thread = a.qid[a.vp[mask]]
        r.times(pt, key, thread, t - a.vt[mask], [7, 30, 91, 182, 365] if 'up' in key else [91], False,
            [65, 240] if 'up' in key else [])
    for key, mask in [('comment', ch), ('resp', ch & (a.cu != a.cowner))]:
        r.times(pt, key, a.cp[mask], t - a.ct[mask], [7, 30, 91, 365])
    r.times(pt, 'allcom', a.qid[a.cp[ch]], t - a.ct[ch], [7, 30, 91, 365])
    r.times(pt, 'answer', a.parent[ans], ag[ans], [7, 30, 91, 365], False, [90])
    pt['ansvmax'] = r.maximum(a.parent[ans], v[ans])
    pt['anslen'] = r.maximum(a.parent[ans], pt['len'][ans])
    pt['ansmean'] = r.mean(a.parent[ans], v[ans])
    pt['anslast'] = r.minimum(a.parent[ans], pt['upAgo'][ans].clip(0))
    pt['ansmin'] = r.minimum(a.parent[ans], (ag[a.parent[ans]] - ag[ans]))
    r.times(pt, 'link', a.lp[lh], t - a.lt[lh], [91, 365])
    r.times(pt, 'linked', a.lto[lh], t - a.lt[lh], [30, 91, 365])
    r.times(pt, 'linkedQ', a.qid[a.lto[lh & (a.lto >= 0)]], t - a.lt[lh & (a.lto >= 0)], [30, 91])
    ed = hh & np.isin(a.hk, [4, 5, 6, 7, 8, 9])
    closed = hh & (a.hk == 10)
    own = ed & (a.hu == a.howner)
    for k, sel in [('edit', ed), ('close', closed), ('otheredit', ed & ~own), ('bump', hh & (a.hk == 50)),
        ('notice', hh & np.isin(a.hk, [24, 25])), ('reopen', hh & (a.hk == 11))]:
        r.times(pt, k, a.hp[sel], t - a.ht[sel], [30, 91, 365] if k in ['edit', 'otheredit', 'bump'] else [])
    # Agreement of the post fields with the historical revision log.
    for k, (rows, changed) in [('title', a.revTitle), ('tag', a.revTags)]:
        use = a.ht[rows] <= t
        last = r.maximum(a.hp[rows[use]], np.flatnonzero(use)).astype(int)
        pt[k + 'Revised'] = (last >= 0) & changed[last]
    # Tag-level history: demand for the topic and prevalence.
    ok = live[a.tagPost]
    tag = a.tag[ok]
    tagpost = a.tagPost[ok]
    tg = Groups(a.ntags)
    size = tg.count(tag)
    for k, z in [('size', size), ('pop', tg.mean(tag, v[tagpost])), ('v91', tg.mean(tag, pt['up91'][tagpost])),
        ('activity', tg.mean(tag, ag[tagpost] < 91))]:
        pt[k + 'tagAvg'] = r.mean(tagpost, z[tag])
        pt[k + 'tagMax'] = r.maximum(tagpost, z[tag])
        pt[k + 'tagMin'] = r.minimum(tagpost, z[tag])
    # Contributions made by each user.
    act = (a.atime <= t) & (a.au >= 0)
    alag = t - a.atime[act]
    au = a.au[act]
    u.times(us, 'act', au, alag, [1, 3, 7, 14, 30, 60, 91, 182, 365, 730, 1095], True, [3, 21, 75, 250, 800])
    us['actLastType'] = np.where(us['actN'] > 0, a.ak[act][u.maximum(au, np.arange(len(au))).astype(int)], -1)
    for k, sel in [('post', live), ('question', q), ('answer', ans)]:
        u.times(us, k, po[sel], ag[sel], [7, 30, 91, 182, 365, 730], True, [30, 165])
    u.times(us, 'comments', a.cu[ch], t - a.ct[ch], [1, 7, 30, 91, 182, 365, 730], True, [30, 165])
    u.times(us, 'owncom', a.cu[ch & (a.cu == a.cowner)], t - a.ct[ch & (a.cu == a.cowner)], [30, 91, 365])
    u.times(us, 'talk', a.cu[ch & (a.cu != a.cowner)], t - a.ct[ch & (a.cu != a.cowner)], [30, 91, 365])
    us['mention'] = u.mean(a.cu[ch], a.at[ch])
    us['comlen'] = u.mean(a.cu[ch], a.clen[ch])
    upost = po[live]
    for k in ['len', 'math', 'code', 'link', 'words', 'ntags', 'weekend', 'hour', 'titleRevised', 'tagRevised',
        'closeN', 'editN', 'acceptedN', 'answerN', 'respN', 'linkedN', 'upN', 'downN', 'favN']:
        us['post_' + k] = u.mean(upost, pt[k][live])
    for k, sel in [('uedit', ed), ('ownedit', own), ('externaledit', ed & ~own)]:
        u.times(us, k, a.hu[sel], t - a.ht[sel], [7, 30, 91, 365])
    us['participation'] = us['commentsN'] / (us['actN'] + 1)
    us['fractionAns'] = us['answerN'] / (us['postN'] + .01)
    us['firstDelay'] = userage - us['actFirst']
    us['ageRatio'] = us['actAgo'] / (userage + 1).clip(1)
    # Interval and seasonal features
    for w in [28, 91, 365]:
        pick = alag < w
        us['day' + str(w)] = u.uniq(au[pick], np.floor(alag[pick]))
        us['prev' + str(w)] = u.count(au[(alag >= w) & (alag < 2 * w)])
    for w in [1, 2]:
        pick = (alag > 365 * w - 91) & (alag <= 365 * w)
        us[f'lastYr{w}'] = u.count(au[pick])
    us['seasons'] = u.uniq(au, alag // 91)
    us['seasRate'] = us['seasons'] / (1 + userage.clip(0) / 91)
    us['recentShare'] = us['act91'] / (us['actN'] + .5)
    us['returnFreq'] = us['actAgo'] * us['actWeeks'] / (us['actSpan'] + 7)
    us['persistance'] = us['actFirst'] / (1 + us['actAgo'].clip(0))
    us['tenure'] = us['actN'] / (91 + userage.clip(0))
    # Votes, replies & comments received by the author.
    for k, sel in [('recvup', up), ('recvdown', down), ('recvaccept', accept), ('recvfav', fav),
        ('questionup', up & (a.typ[a.vp] == 1)), ('answerup', up & (a.typ[a.vp] == 2))]:
        u.times(us, k, a.vowner[sel], t - a.vt[sel], [7, 30, 91, 182, 365] if 'up' in k else [30, 91],
            k == 'recvup', [120] if 'up' in k else [])
    reply = ch & (a.cu != a.cowner)
    u.times(us, 'replied', a.cowner[reply], t - a.ct[reply], [1, 3, 7, 30, 91, 365])
    u.times(us, 'answered', po[a.parent[ans]], ag[ans], [1, 7, 30, 91, 365])
    u.times(us, 'threadUp', po[a.qid[uv]], agevote, [7, 30, 91, 182, 365], False, [60, 180])
    u.times(us, 'qupOther', po[a.qid[uv[a.parent[uv] >= 0]]], agevote[a.parent[uv] >= 0], [30, 91, 365])
    us['recentRelative'] = us['actAgo'] - us['repliedAgo']
    # Approximate reputation and distance to badge criteria.
    repup = 10 * us['recvupN'] - (5 * us['questionupN'] if t < days(pd.Timestamp('2019-11-13')) else 0)
    rep = 1 + repup + 15 * us['recvacceptN'] - 2 * us['recvdownN'] + 2 * u.count(po[a.qid[a.vp[accept]]])
    us['rep'] = rep
    us['possibleAssoc'] = (us['net_age'] > 7)
    us['repAdj'] = rep + 100 * us['possibleAssoc']
    u.times(us, 'badge', a.bu[bh], t - a.bt[bh], [1, 7, 30, 60, 91, 180, 365, 730], True, [30, 120])
    for lev in [1, 2, 3]:
        sel = bh & (a.bk == lev)
        u.times(us, 'medal' + str(lev), a.bu[sel], t - a.bt[sel], [91])
    for name in ['Scholar', 'Yearling', 'Nice Question', 'Nice Answer', 'Teacher', 'Student', 'Editor',
        'Supporter', 'Informed', 'Autobiographer', 'Commentator', 'Popular Question', 'Notable Question',
        'Famous Question', 'Enthusiast', 'Curious', 'Custodian', 'Critic', 'Revival', 'Promoter', 'Benefactor',
        'Good Answer', 'Good Question', 'Enlightened']:
        sel = bh & (a.bn == name)
        u.times(us, name.replace(' ', ''), a.bu[sel], t - a.bt[sel])
    yr = us['YearlingN']
    us['birthday'] = 365.25 - (userage % 365.25)
    us['anniversary'] = us['birthday'] < 91.25
    us['due'] = (yr + 1) * 365.25 - userage
    us['validYr'] = us['due'] <= 91
    us['missingYr'] = userage // 365.25 - yr
    for label, rep0 in [('local', rep), ('network', rep + 100), ('auto', us['repAdj'])]:
        dt = rep0 - (1 + 200 * (yr + 1))
        us['diffRep' + label] = dt
        us['ann' + label] = (dt >= 0) & (us['due'] <= 91) & (us['due'] >= -2)
        us['due' + label] = np.where(us['due'] <= 91, dt, -2000)
        us['fraction' + label] = dt / (1 + rep0.clip(0))
        us['yearlingRate' + label] = -dt / (10 * us['recvup91'] + 15)
        us['canEarn' + label] = (us['due'] <= 91) & (dt >= -10)
    us['bioDue'] = ((us['profile'] == 3) & (us['AutobiographerN'] == 0))
    us['popGap'] = us['questionN'] - us['PopularQuestionN']
    us['notaGap'] = us['PopularQuestionN'] - us['NotableQuestionN']
    us['fameGap'] = us['NotableQuestionN'] - us['FamousQuestionN']
    us['popRatio'] = us['PopularQuestionN'] / (us['questionN'] + .001)
    us['answerRatio'] = us['answeredN'] / (us['questionN'] + .001)
    us['viewRate'] = us['threadUp91'] / (1 + us['questionN'])
    us['oldScore'] = us['threadUpN'] - us['threadUp365']
    for tag, sel in [('q', q), ('a', ans)]:
        own = po[sel]
        s = score[sel]
        for k in ['upN', 'up91', 'up365', 'upExp200', 'votescore', 'favN', 'downN', 'commentN', 'linkedN',
            'late',
            'yearRate'] + (['allupN', 'otherupN', 'allup91', 'allup365', 'allupExp240', 'ansvmax', 'ntags',
            'answerN', 'poptagAvg', 'v91tagAvg'] if tag == 'q' else []):
            us[tag + 'max' + k] = u.maximum(own, pt[k][sel])
        for goal in [1, 10, 25, 100]:
            us[tag + 'score' + str(goal)] = u.count(own[s >= goal])
            us[tag + 'near' + str(goal)] = u.count(own[s == goal - 1])
        gap = np.where(s < 1, 1 - s, np.where(s < 10, 10 - s, np.where(s < 25, 25 - s, 100 - s)))
        us[tag + 'gap'] = u.minimum(own, gap)
        us[tag + 'speedgap'] = u.minimum(own, gap / (pt['upExp200'][sel] + .04))
        us[tag + 'nine'] = u.count(own, (s == 9) * (pt['upExp200'][sel] + .03))
        us[tag + 'zero'] = u.count(own, (s == 0) * (pt['upExp200'][sel] + .03))
    # Author properties associated with a question. Profile & achievement
    # records can also help infer how much attention a question is getting.
    for k in ['net_age', 'biolen', 'accountAge', 'defaultname', 'profile', 'actN', 'actAgo', 'answerN',
        'questionN', 'commentsN', 'rep', 'PopularQuestionN', 'PopularQuestionAgo', 'FamousQuestionN',
        'FamousQuestionAgo', 'NotableQuestionAgo', 'NotableQuestionN', 'badgeN', 'badgeAgo', 'recvup91',
        'recvupN', 'qmaxupN', 'qmaxallupN', 'threadUpN', 'threadUp91', 'threadUp365', 'StudentN', 'ScholarN']:
        pt['author' + k] = us[k][po]
    pt['authorShare'] = pt['allupN'] / (pt['authorthreadUpN'] + .1)
    pt['authorRecentShare'] = pt['allup91'] / (pt['authorthreadUp91'] + .1)
    return us, pt


def generate():
    root = WORK / 'stack_feat'
    root.mkdir(exist_ok=True, parents=True)
    t0s = sorted(pd.to_datetime(B.train('user-badge').timestamp.unique()))[-22:] + [B.cut]
    files = [(root /f'{i}_users.parquet', root /f'{i}_posts.parquet') for i in range(len(t0s))]
    a = load()
    log('stack ready', a.nu, a.nr)
    for (uf, pf), t in zip(files, t0s):
        ux, px = snapshot(a, t)
        dt = float((B.cut - t) / DAY)
        for path, feats, idx in [(uf, ux, np.flatnonzero(a.ut <= float((t - ORIGIN) / DAY))),
            (pf, px, np.flatnonzero((a.pt <= float((t - ORIGIN) / DAY)) & (a.typ == 1)))]:
            fr = pl.DataFrame({k: np.asarray(v[idx], dtype=np.float32) for k, v in feats.items()})
            # columns shared across an entire snapshot are not computed on query rows
            fr = fr.with_columns(Id=pl.Series(idx), timestamp=pl.lit(t.to_pydatetime()).cast(pl.Datetime('ns')),
                time=pl.lit(-dt), quarter=pl.lit(t.month // 3))
            log(t.date(), path.name, len(fr), fr.width)
            fr.write_parquet(path, compression='zstd', compression_level=1)
            del fr
        del ux, px, feats
    return files
