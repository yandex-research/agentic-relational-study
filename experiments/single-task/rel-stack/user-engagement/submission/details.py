"""More specific features of the Stack Exchange activity/reputation system."""
import numpy as np
import polars as pl
from features import as_np, key, prefix, ratio, changes, delta, first_instance
from database import days, ACTIVE


def background(x, db):
    users = db.users
    h = x.eng
    u, t = as_np(users, 'Id'), as_np(users, 't')
    index = np.minimum(np.searchsorted(u, x.u), len(u) - 1)
    match = (u[index] == x.u) & (t[index] <= x.t)
    def add(n, a): x.add('bg_' + n, np.where(match, a[index], -1.))
    a = np.nan_to_num(as_np(users, 'AccountId'))
    # Account associations. Track a robust rolling envelope of new ids over
    # time (some accounts are merges so not all timestamps are in order).
    top = (pl.Series(a).rolling_quantile(.99, interpolation='lower', window_size=140, min_samples=1)
         .cum_max().shift(1, fill_value=0).to_numpy())
    close = (a >= top)
    prev = pl.Series(a).rolling_max(30, min_samples=1).shift(1, fill_value=0).to_numpy()
    record = (prev < a) & close
    gap = prev - a
    add('recent', np.maximum(0, (top - a) / 4000.))
    add('prev', gap)
    add('record', record)
    # More clues as to whether an account is linked or the start of a
    # question-specific anonymous visit.
    name = pl.col('DisplayName').fill_null('')
    about = pl.col('AboutMe').fill_null('')
    link = pl.col('WebsiteUrl').fill_null('')
    loc = pl.col('Location').fill_null('')
    q = users.select(
        name_full=name.str.contains('[A-Z][a-z]+ [A-Z][a-z]+'),
        nonenglish=name.str.contains(r'[^\x00-\x7F]'),
        digit=name.str.extract('(?i)^user([0-9]+)$', 1).cast(pl.Float64, strict=False).fill_null(0),
        location1=loc.str.contains('(?i)USA|United States|Canada|\\b(CA|NY|IL|MA|TX)\\b'),
        location2=loc.str.contains('(?i)Europe|United Kingdom|UK|Germany|France|London|Britain|Australia|Netherlands|Switzerland|Italy|Spain|Sweden|Denmark|Norway|Austria|Brasil|Brazil'),
        location3=loc.str.contains('(?i)India|China|Singapore|Taiwan|Japan|Korea|Pakistan|Bangladesh|Hong Kong'),
        academic=about.str.contains('(?i)univers|ph[. ]?d|professor|research|academ|graduate|postdoc|doctoral'),
        datascientist=about.str.contains('(?i)data scien|machine learn|statisti|math|computational|deep learn|analytics|econometr|bayesi|economi|quantita'),
        pr_lang=about.str.contains('(?i)\\b(R|Stata|SAS|Julia|pandas|SPSS|python|scikit)\\b'),
        pr_web=link.str.contains('(?i)github|[.]edu|ac[.]|research|[.]io|blog|linkedin|[.]me|science|[.]dev|wordpress'),
        pr_net=about.str.contains('(?i)stack|github|twitter|blog|linkedin|schema|mathoverflow|researchgate'),
        expert=name.str.contains('(?i)student|phd|research|science|analyst|grad|scientist|econ|program|linear|dist|model|python|coding|code|physic|nerd|matrix|stochast|ml[a-z]|^[Rr]user|sample|regress'),
    )
    for n in q.columns:
        if n != 'digit':
            add(n, as_np(q, n))
    # Approximate differences between a default handle originating on this
    # site vs a handle carried over from a different one.
    num = as_np(q, 'digit')
    add('usernum', np.where(num > 0, num / (u + 1), 0))
    x.add('bg_guest_new', (t[index] == h.first(h.t)) & match & record[index])


def rep_features(x, db):
    """Evidence for cross-site reputation: using a privilege on Stack
    Exchange earlier than local reputation alone is likely to allow."""
    inc = db.incoming
    v = inc.filter(pl.col('kind').is_in([1, 2, 3]))
    k = as_np(v, 'kind')
    pk = as_np(v, 'pkind')
    pts = 10 * (k == 2) + 15 * (k == 1) - 2 * (k == 3)
    # Question upvotes used to give 5. The change (Nov 2019) also
    # revalued past question upvotes.
    old_pts = pts - 5 * ((pk == 1) & (k == 2))
    hv = x.history(v)
    h = x.eng
    def rep(time):
        stop = np.searchsorted(hv.key, key(x.u, time), 'right')
        def measure(a):
            c = prefix(a)
            return c[stop] - c[hv.lo]
        return np.where(time < days('2019-11-13'), measure(old_pts), measure(pts))
    now = rep(x.t)
    earned = rep(h.last(h.t))
    x.add('rp_later', now - earned)
    b = db.badges
    e = db.events
    c = pl.col
    checks = [('supp', b.filter(c('Name') == 'Supporter'), 15),
            ('down', b.filter(c('Name') == 'Critic'), 125),
            ('year', b.filter(c('Name') == 'Yearling'), 200),
            ('else', e.filter((c('kind') == 4) & (c('u') != c('asker')).fill_null(True) & (c('u') != c('author')).fill_null(True)), 50),
            ('bounty', e.filter(c('kind') == 5), 75)]
    bonus = np.zeros(len(x.u), dtype=np.int32)
    signal = []
    for name, events, cost in checks:
        m = x.history(events.sort(['u', 't']))
        at = m.first(m.t)
        gained = rep(at)
        low = (m.n > 0) & (gained + 1 < cost)
        bonus += low
        signal.append(m.n > 0)
        if name in ['supp', 'else']:
            x.add('rp_' + name + '_net', low)
            x.add('rp_' + name + '_at', np.where(m.n > 0, gained, -1))
    x.add('rp_bonus', bonus)
    x.add('rp_usages', sum(np.int32(a) for a in signal))
    x.add('rp_est', now + (bonus > 0) * 100)
    top = np.maximum.accumulate(hv.u * 10000000 + (prefix(pts)[1:]))
    # Time since achieving a threshold.
    for j in [15, 50]:
        entitled = (top - hv.u * 10000000 - prefix(pts)[np.searchsorted(hv.u, hv.u)] + 1 >= j)
        r = hv.sliced(entitled)
        x.add('rp_after' + str(j), np.where(r.n > 0, h.after(r.first(r.t)), 0))
    bstream = x.history(db.badges.filter(pl.col('Name').is_in(ACTIVE + ['Autobiographer'])).sort(['u', 't']))
    x.add('rp_badge_recent', bstream.after(h.last(h.t) + 3))
    x.add('rp_badge_ago', bstream.ago)
    related = db.actions.filter(pl.col('kind').is_in([6, 8, 9]))
    h2 = x.history(related)
    x.add('rp_nonpost_days', h2.sum(changes(h2.u, np.floor(h2.t))))


def cadence(x, db):
    h = x.eng
    act = x.history(db.actions)
    ad = act.sliced(changes(act.u, np.floor(act.t)))
    ed = h.sliced(changes(h.u, np.floor(h.t)))
    for p, r in [('day', ad), ('main', ed), ('th', x.th)]:
        def add(n, a): x.add('tm_' + p + '_' + n, a)
        gap = delta(r.u, r.t)
        if p in ['main', 'th']:
            # Number of activity days / threads during the latest session
            # if it takes 14 days of inactivity to end a session.
            sessions = (gap > 14) | np.r_[True, r.u[1:] != r.u[:-1]]
            s = r.sliced(sessions)
            add('last_size', 1 + r.after(s.last(s.t)))
        if p == 'main':
            add('sqrtrate', (r.n + .5) / (r.oldest() + 7)**.7)
        if p == 'th':
            add('gaplogmean', ratio(r.sum(np.log1p(gap)), r.n - 1))
        if p in ['day', 'main']:
            # Spaced events count more than tightly packed visits.
            n = 180 if p == 'day' else 30
            val = r.sum(gap / (n + gap))
            add(f'spaced{n}', (val + 1) / (r.ago + n))
        if p in ['day', 'th']:
            # Truncated heavy-tailed shot noise over previous active days
            # / over starts of interactions with distinct threads.
            sums = [np.zeros(len(x.u)) for _ in range(3)]
            for i in range(30):
                age = x.t - r.last(r.t, lag=i)
                for j, scale in enumerate([3, 40, 365]):
                    sums[j] += np.where(r.n > i, scale / (scale + age), 0.)
            for j in range(len(sums)):
                add('decay' + str(j), sums[j])
    # Past quarter(s) relative to this time of year.
    cnt = np.zeros(len(x.u))
    for year in range(1, 5):
        t = x.t - 365 * year
        cnt += (ed.after(t) - ed.after(t + 91)) / year
    x.add('tm_season91', cnt)


def responses(x, db):
    h = x.eng
    # For each answer or comment received, did the user participate again
    # shortly after? Was their return mostly reactions to others' replies?
    e = db.incoming.filter(pl.col('kind').is_in([20, 21, 24]))
    r = x.history(e)
    sender = e['sender'].fill_null(-1).to_numpy()
    def add(n, a): x.add('rsp_' + n, a)
    add('senders', r.sum(first_instance(r.u, sender)))
    add('3day', r.after(x.t - 3))
    add('recent', r.after(h.last(h.t)))
    add('post_dormant', r.after(h.last(h.t) + 30))
    # Reaction latency. Count the reactions at the time of the *later*
    # event. The notification and the response are then both observable.
    stream = x.history(db.actions)
    n = 'a'
    prior = np.searchsorted(r.key, stream.key, 'left') - 1
    delay = np.where((prior >= 0) & (r.u[prior] == stream.u), stream.t - r.t[prior], 1e5)
    recent = delay <= 3
    reply = stream.sliced(recent)
    add(n + '_frac', stream.mean(recent))
    add(n + '_speed', reply.mean(np.log1p(delay[recent] * 1440)))
    add(n + '_fast', stream.mean(delay < 1 / 24))
    add(n + '_last_unprompted', stream.sliced(~recent).ago)
    react = first_instance(stream.u, prior) & recent
    add(n + '_rate', ratio(stream.sum(react), r.n))
    add(n + '_times', stream.sum(react))
    add(n + '_revisit', stream.sliced((delay < 3) & (delta(stream.u, stream.t) > 30)).n)
    k = as_np(db.events, 'kind')
    thread = db.events['thread'].fill_null(-1).to_numpy()
    # State of the most recent posted question/answer and interacted thread
    for name, mask in [('q', k == 1), ('a', k == 2)]:
        r = h.sliced(mask)
        pid = r.last(thread[mask] if name == 'q' else as_np(db.events, 'p')[mask], -1).astype('int64')
        sent = db.incoming.filter(pl.col('pkind') == (1 if name == 'q' else 2)).sort(['p', 't'])
        kp = as_np(sent, 'kind')
        p, t = as_np(sent, 'p'), as_np(sent, 't')
        lo = np.searchsorted(p, pid)
        hi = np.searchsorted(key(p, t), key(pid, x.t), 'right')
        for j, q in [('up', kp == 2), ('dn', kp == 3), ('ans', kp == 20), ('com', kp == 21)]:
            if name == 'a' and j not in ['up', 'com']: continue
            c = prefix(q)
            add(name + '_' + j, c[hi] - c[lo])
    # How embedded are they in the community? Densities of interactions
    # with prolific contributors, measured just before each event.
    stream = x.history(e)
    others = (sender >= 0) & (sender != stream.u)
    m = stream.sliced(others)
    who = sender[others]
    before = np.searchsorted(h.key, key(who, m.t), 'left') - np.searchsorted(h.u, who)
    add('react_net_avg', m.mean(np.log1p(before)))
    add('react_net_any', m.sum(before > 1000))


def details(x, db):
    background(x, db)
    rep_features(x, db)
    cadence(x, db)
    responses(x, db)
