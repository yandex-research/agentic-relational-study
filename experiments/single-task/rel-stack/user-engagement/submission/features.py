"""As-of features. All event aggregates are prefix/range aggregates in user time."""
import numpy as np
import polars as pl
from database import DAY


def as_np(table, col):
    return table[col].to_numpy()


def key(u, t):
    # Unique lexicographic (user id, millisecond) key. The source timestamps
    # have millisecond resolution. No mixing between subjects.
    return (u.astype('int64') << 41) + np.rint(np.asarray(t, dtype=np.float64) * 86400000).astype('int64')


def changes(u, x):
    return np.r_[True, (u[1:] != u[:-1]) | (x[1:] != x[:-1])]


def first_instance(u, x):
    # First occurrence of each (user, value), input already chronological
    return pl.DataFrame({'u':u, 'x':x}).select(pl.struct('u', 'x').is_first_distinct()).to_series().to_numpy()


def prefix(x):
    a = np.empty(len(x) + 1, dtype=np.float64)
    a[0] = 0
    np.cumsum(x, dtype=np.float64, out=a[1:])
    return a


def delta(u, t):
    return np.maximum(0, np.where(u != np.roll(u, 1), 0, t - np.roll(t, 1)))


def ratio(a, b):
    return a / np.maximum(b, 1)


class Hist:
    # The slice [lo[i], hi[i]) is exactly the ith example's history:
    # all events with its user id and timestamp <= its query time.
    def __init__(self, x, u, t):
        """x has the examples and reference times; u,t is a stream sorted by user and time."""
        self.x, self.u, self.t = x, u, t
        self.key = key(u, t)
        self.lo = np.searchsorted(u, x.u)
        self.hi = np.searchsorted(self.key, x.key, side='right')
        self.n = self.hi - self.lo
        self.ago = self.age()

    def last(self, a, default=0, lag=0):
        return np.where(self.n > lag, a[self.hi - 1 - lag], default)

    def first(self, a, default=0, lag=0):
        return np.where(self.n > lag, a[np.minimum(self.lo + lag, len(a) - 1)], default)

    def age(self, lag=0):
        return np.where(self.n > lag, self.x.t - self.last(self.t, lag=lag), -1)

    def oldest(self):
        return np.where(self.n > 0, self.x.t - self.first(self.t), -1)

    def span(self):
        return self.last(self.t) - self.first(self.t)

    def sum(self, a):
        c = prefix(a)
        return c[self.hi] - c[self.lo]

    def mean(self, a):
        return ratio(self.sum(a), self.n)

    def after(self, time):
        return np.maximum(0, self.hi - np.searchsorted(self.key, key(self.x.u, time), side='right'))

    def recent(self, days):
        return self.after(self.x.t - days)

    def max(self, a, scale=32768):
        # For non-negative values less than scale.
        offsets = self.u.astype('float64') * scale
        return self.last(np.maximum.accumulate(offsets + a) - offsets)

    def sliced(self, mask):
        return Hist(self.x, self.u[mask], self.t[mask])

    def basic(self, name, full=False, windows=()):
        add = self.x.add
        add(name + '_n', self.n)
        add(name + '_ago', self.ago)
        if full:
            add(name + '_span', self.span())
            add(name + '_first', self.oldest())
            add(name + '_lag1', self.age(1))
        for d in windows:
            add(name + f'_in{d}', self.recent(d))


class Features:
    def __init__(self, rows):
        self.data = {}
        self.u = rows.OwnerUserId.to_numpy().astype('int64')
        self.t = rows.timestamp.to_numpy().astype('datetime64[ns]').astype('int64') / DAY
        self.key = key(self.u, self.t)

    def add(self, name, value):
        if name in self.data:
            raise ValueError(f'duplicate name {name}')
        self.data[name] = np.asarray(value, dtype='float32')

    def history(self, table):
        return Hist(self, as_np(table, 'u'), as_np(table, 't'))

    def make(self, rows, db, more=()):
        self.usage(db)
        self.profile(db)
        self.activities(db)
        self.rewards(db)
        self.feedback(db)
        for method in more:
            method(self, db)
        return pl.DataFrame({'uid': self.u, 'date': self.t.astype('int32'),
                             'target': rows['contribution'].to_numpy(dtype='float32'), **self.data})

    def rhythm(self, h, name, full):
        def add(f, a): self.add(name + '_' + f, a)
        u, t = h.u, h.t
        gaps = delta(u, t)
        days = h.sliced(changes(u, np.floor(t)))
        nd = days.n
        add('days', nd)
        add('weeks', h.sum(changes(u, np.floor(t / 7))))
        add('months', h.sum(changes(u, np.floor(t / 30.44))))
        add('years', h.sum(changes(u, np.floor(t / 365.25))))
        add('day2', days.age(1))
        add('day3', days.age(2))
        add('day5', days.age(4))
        add('day11', days.age(10))
        add('days_rate', nd / (h.oldest() + 3))
        add('evt_per_day', ratio(h.n, nd))
        for d in (7, 30, 91, 365):
            add('days' + str(d), days.recent(d))
        add('gap_last', h.last(gaps))
        maxgap = h.max(gaps)
        add('gap_max', maxgap)
        add('overdue', (h.ago + 3) / (maxgap + 3))
        add('overdue_day', (h.ago + 3) / ((h.span() + 3) / np.maximum(nd - 1, 1) + 3))
        add('frac_age', ratio(h.ago + 1, h.oldest() + 1))
        add('mean_age', self.t - h.mean(t))
        for d in (.25, 1, 7, 30, 90, 365):
            add('ret' + str(d), h.sum(gaps > d))
        add('mean_loggap', ratio(h.sum(np.log1p(gaps)), h.n - 1))
        if full:
            for i in [1, 2, 4, 9, 24, 49]:
                add('back' + str(i), h.age(i))
            for d in [0.125, 1, 7, 30, 90, 365]:
                add('end' + str(d), h.after(h.last(t) - d))
            for d in [2, 14, 60, 182, 730]:
                add('days' + str(d), days.recent(d))
            add('days_before_30', days.after(h.last(t) - 30))
            add('days_before_365', days.after(h.last(t) - 365))
            for d in [1, 7, 30, 90]:
                start = np.where(gaps > d, t, 0.)
                start = np.where(np.r_[True, u[1:] != u[:-1]], t, start)
                add('last_run' + str(d), h.last(t) - h.max(start))
            add('gap_second', h.last(gaps, lag=1))
            add('gap_initial', h.first(gaps, lag=1))
            add('loggap_std', np.sqrt(np.maximum(0, h.mean(np.log1p(gaps)**2) - h.mean(np.log1p(gaps))**2)))
            add('gap_rms', np.sqrt(ratio(h.sum(gaps**2), h.n - 1)))
            add('max_pause', (maxgap + 1) / (h.span() + 1))
            add('pace', (h.span() + 2) / np.maximum(nd - 1, 1))
            add('typical_age', self.t - days.mean(days.t))
            add('weekend', h.mean((np.floor(t) + 3)%7 >= 5))
            add('last_weekday', (np.floor(h.last(t)) + 3)%7)
            add('last_hour', h.last(t)%1)
            for phase in ('sin', 'cos'):
                fun = getattr(np, phase)
                add('hour_' + phase, h.mean(fun(2 * np.pi * t)))
                add('season_' + phase, h.mean(fun(2 * np.pi * t / 365.25)))
            for d in [30, 91, 365]:
                # Activity within the prior year(s) at the same time of year.
                add('yearly' + str(d), days.after(self.t - 365) - days.after(self.t - 365 + d))
            # Power-law recency/frequency proxies at the active-day level.
            for d in [10, 90, 365]:
                cnt = np.zeros(len(self.u))
                for i in range(10):
                    age = self.t - days.last(days.t, lag=i)
                    cnt += np.where(nd > i, d / (d + age), 0.)
                add('memory' + str(d), cnt)

    def usage(self, db):
        add = self.add
        e = db.events
        h = self.history(e)
        self.eng = h
        k = as_np(e, 'kind')
        h.basic('evt', windows=(1, 3, 7, 14, 30, 60, 91, 180, 365, 730))
        add('evt_span', h.span())
        add('evt_first', h.oldest())
        self.rhythm(h, 'evt', True)
        me = h.u
        q, a, c = k == 1, k == 2, k == 4
        mine = as_np(e, 'asker') == me
        by_me = as_np(e, 'author') == me
        other = ~mine & ~by_me
        # Number of distinct question threads and movement between them
        tid = e['thread'].fill_null(-1).to_numpy()
        first = first_instance(me, tid)
        th = h.sliced(first)
        self.th = th
        th.basic('thread', True, (30, 91, 365))
        add('thread_ret', th.sum(delta(th.u, th.t) > 1))
        add('thread_ret30', th.sum(delta(th.u, th.t) > 30))
        add('thread_days', th.sum(changes(th.u, np.floor(th.t))))
        add('thread_variety', ratio(th.n, h.n))
        add('thread_idle', th.ago - h.ago)
        add('thread_rate', th.n / (h.oldest() + 10))
        add('thread_gap_max', th.max(delta(th.u, th.t)))
        add('thread_switch', h.sum(changes(me, tid)))
        add('thread_respond', h.mean(~first))
        add('evt_nposts', h.sum(first_instance(me, e['p'].fill_null(-1).to_numpy())))
        for name, mask in [('q', q), ('a', a), ('com', c), ('post', k <= 3), ('away', other), ('ownq', mine)]:
            r = h.sliced(mask)
            r.basic('ev_' + name, True, (30, 91, 365))
            add('ev_' + name + '_days', r.sum(changes(r.u, np.floor(r.t))))
            add('ev_' + name + '_frac', ratio(r.n, h.n))
            add('ev_' + name + '_gap', r.max(delta(r.u, r.t)))
            if name in ['q', 'a', 'away', 'com']:
                add('ev_' + name + '_lt', h.last(mask))
                add('ev_' + name + '_init', h.first(mask))
        for name, mask in [('bounty', k == 5), ('reply', c & by_me), ('tomyq', c & mine & ~by_me),
                           ('elsewhere', c & other), ('self_answer', a & mine), ('others_a', a & ~mine)]:
            h.sliced(mask).basic('ev_' + name)
        self.nq = h.sum(q)
        self.na = h.sum(a)
        self.nc = h.sum(c)
        add('ev_comment_rate', self.nc / (self.nq + self.na + 1))
        add('ev_answer_frac', ratio(self.na, self.nq + self.na))
        add('ev_replies_per_q', ratio(h.sum(c & mine), self.nq))
        interaction = h.sliced(~q)
        thread_age = np.maximum(0, np.nan_to_num((h.t - as_np(e, 'qt'))[~q]))
        add('ev_thread_age', interaction.mean(np.log1p(thread_age)))
        add('ev_thread_old', interaction.mean(thread_age > 90))
        add('ev_thread_latest', interaction.last(thread_age))
        add('ev_thread_initial', interaction.first(thread_age))
        add('ev_old_other', h.sum(other & (h.t - as_np(e, 'qt') > 30)))
        add('ev_first_others', h.sum(first & other))

    def profile(self, db):
        h, add = self.eng, self.add
        users = db.users
        u, t = as_np(users, 'Id'), as_np(users, 't')
        index = np.minimum(np.searchsorted(u, self.u), len(u) - 1)
        match = (u[index] == self.u) & (t[index] <= self.t)
        def at(a, default=-1.): return np.where(match, a[index], default)
        gap = np.where(match, h.first(h.t) - t[index], -10000.)
        add('reg_age', np.where(match, self.t - t[index], -1))
        add('reg_gap', gap)
        add('reg_zero', gap == 0)
        add('reg_start', np.where(match, h.last(h.t) - t[index], -1))
        add('reg_hour', at(t%1))
        add('reg_weekend', at((np.floor(t) + 3)%7 >= 5))
        # AccountId is network-wide. Estimate age on the wider network by
        # comparing with an online upper frontier of recently joining accounts.
        acct = np.nan_to_num(as_np(users, 'AccountId'))
        frontier = (pl.Series(acct).rolling_quantile(.98, interpolation='lower', window_size=100, min_samples=1)
                    .cum_max().shift(1, fill_value=0).to_numpy())
        dt = frontier - acct
        net_time = t[np.minimum(np.arange(len(u)), np.searchsorted(frontier, acct))]
        net_age = t - net_time
        add('reg_net_gap', at(net_age))
        add('reg_net_diff', at(dt))
        add('reg_net_frac', at(ratio(acct, frontier)))
        add('reg_net_age', np.where(match, self.t - net_time[index], -1))
        add('reg_net_first', np.where(match, h.first(h.t) - net_time[index], -1))
        add('reg_account', at(acct))
        name = pl.col('DisplayName').fill_null('')
        about = pl.col('AboutMe').fill_null('')
        web = pl.col('WebsiteUrl').fill_null('')
        loc = pl.col('Location').fill_null('')
        props = users.select(
            name_len=name.str.len_chars(), default=name.str.contains('(?i)^user[0-9]+$'),
            name_num=name.str.count_matches('[0-9]'), name_space=name.str.contains(' '),
            name_upper=name.str.count_matches('[A-Z]'), name_nonalpha=name.str.count_matches('[^a-zA-Z0-9 ]'),
            name_stat=name.str.contains('(?i)stat|math|data|model|bayes|learn|quant|regress|logit|gauss|predict|scien|test|analys|machine|probab|random'),
            website=web.str.len_chars(), https=web.str.starts_with('https:'),
            github=web.str.contains('(?i)git(hub|lab)|linkedin'),
            location=loc.str.len_chars(), commas=loc.str.count_matches(','),
            about=about.str.len_chars(), about_links=about.str.count_matches('<a '),
            about_stat=about.str.contains('(?i)stat|math|data|model|bayes|econom|analytics|learning|algorithm|probability|neural|biolog|epidemi|psych|econometr|machine|research|quant|analysis|\\bR\\b|inference'),
            about_study=about.str.contains('(?i)study|student|graduate|school|university|research|ph\\.?d|master|bachelor|professor|academic|scientist'),
            about_coder=about.str.contains('(?i)engin|programm|softw|develop|compu|web|python|java|cod'),
            about_links2=about.str.contains('noreferrer'), about_paras=about.str.count_matches('<p>'),
        )
        for n in props.columns:
            add('pr_' + n, at(as_np(props, n)))
        add('pr_complete', at(sum((as_np(props, n) > 0).astype(int) for n in ['location', 'website', 'about'])))

    def activities(self, db):
        h, add, e = self.history(db.actions), self.add, self.eng
        k = as_np(db.actions, 'kind')
        h.basic('act', True, (1, 7, 30, 91, 365))
        self.rhythm(h, 'act', False)
        add('act_after', h.after(e.last(e.t)))
        add('act_after1', h.after(e.last(e.t) + 1))
        add('act_diff', e.ago - h.ago)
        add('act_prior', e.oldest() - h.oldest())
        add('act_delay_ratio', (h.ago + 2) / (e.ago + 2))
        for n, mask in [('accept', k == 6), ('selfedit', k == 7), ('extedit', k == 8), ('badge', k == 9), ('extra', k > 5)]:
            r = h.sliced(mask)
            r.basic('ac_' + n, windows=(91, ))
            add('ac_' + n + '_after', r.after(e.last(e.t)))
            add('ac_' + n + '_frac', ratio(r.n, self.nq if n == 'accept' else e.n))
            if n in ('extra', 'badge'):
                add('ac_' + n + '_span', r.span())
                add('ac_' + n + '_diff', np.where(r.n > 0, e.ago - r.ago, 0))
                add('ac_' + n + '_days', r.sum(changes(r.u, np.floor(r.t))))
        self.act = h

    def rewards(self, db):
        b = db.badges.sort(['u', 't'])
        h, add = self.history(b), self.add
        h.basic('bdg', True, (30, 91, 365))
        add('bdg_days', h.sum(changes(h.u, np.floor(h.t))))
        add('bdg_uniq', h.sum(first_instance(h.u, b['Name'].to_numpy())))
        add('bdg_silver', h.sum(as_np(b, 'Class') <= 2))
        add('bdg_gold', h.sum(as_np(b, 'Class') == 1))
        add('bdg_tag', h.sum(as_np(b, 'TagBased')))
        add('bdg_per_action', ratio(h.n, self.eng.n))
        add('bdg_after', h.after(self.eng.last(self.eng.t)))
        add('bdg_since', h.oldest() - self.eng.oldest())
        for names in ['Autobiographer', 'Student', 'Scholar', 'Teacher', 'Informed', 'Editor', 'Supporter', 'Yearling', 'Critic',
                      'Popular Question|Notable Question|Famous Question', 'Tumbleweed', 'Commentator',
                      'Enthusiast|Fanatic', 'Caucus|Constituent', 'Custodian', 'Curious', 'Nice Answer|Nice Question',
                      'Citizen Patrol', 'Revival|Necromancer']:
            r = h.sliced(b['Name'].is_in(names.split('|')).to_numpy())
            name = 'b_' + names.split('|')[0].replace(' ', '_')
            add(name, r.ago)
            if names in ['Autobiographer', 'Editor', 'Supporter', 'Informed', 'Student', 'Scholar']:
                add(name + '_delay', np.where(r.n, self.eng.oldest() - r.ago, -9999))
                add(name + '_has', r.n)
            else:
                add(name + '_n', r.n)
        add('pr_bio_status', 2 * (self.data['pr_about'] > 0) + self.data['b_Autobiographer_has'])

    def feedback(self, db):
        b = db.incoming
        h, add = self.history(b), self.add
        k, pk = as_np(b, 'kind'), as_np(b, 'pkind')
        h.basic('in_all', windows=(7, 30, 91, 365))
        add('in_uniq', h.sum(first_instance(h.u, as_np(b, 'p'))))
        add('in_diff', np.where(h.n, self.eng.ago - h.ago, 0))
        add('in_after', h.after(self.eng.last(self.eng.t)))
        add('in_rate', ratio(h.n, self.nq + self.na))
        dv, up = k == 3, k == 2
        comments = k == 21
        ans = k == 20
        val = h.sum(up * 10 - dv * 2 + 15 * (k == 1))
        add('in_rep', val)
        add('in_rep_rate', ratio(val, self.nq + self.na))
        add('in_rep_per_day', val / (self.eng.oldest() + 10))
        add('in_neg_frac', ratio(h.sum(dv), h.sum(up | dv)))
        for name, mask in [('ans', ans), ('com', comments), ('up', up), ('down', dv), ('accepted', k == 1),
                          ('vote16', k == 16), ('edited', k == 22), ('closed', k == 23), ('onans', k == 24),
                          ('react', comments | ans), ('anyvote', k <= 16)]:
            r = h.sliced(mask)
            pre = 'in_' + name
            r.basic(pre, windows=(91, ))
            add(pre + '_rate', ratio(r.n, self.nq if name in ('ans', 'closed', 'onans') else self.na if name == 'accepted' else self.nq + self.na))
            if name in ('react', 'anyvote', 'ans', 'com', 'up'):
                add(pre + '_after', r.after(self.eng.last(self.eng.t)))
                add(pre + '_recent', r.recent(7))
                add(pre + '_year', r.recent(365))
                add(pre + '_timelag', np.where(r.n, self.eng.ago - r.ago, 0))
                d = r.t - as_np(b, 'pt')[mask]
                add(pre + '_old', r.sum(d > 30))
                add(pre + '_avgdelay', r.mean(np.log1p(np.maximum(d, 0))))
                uniq = r.sum(first_instance(r.u, as_np(b, 'p')[mask]))
                add(pre + '_posts', uniq)
                add(pre + '_frac', ratio(uniq, self.nq if name == 'ans' else self.nq + self.na))
        for name, mask in [('upq', up & (pk == 1)), ('upa', up & (pk == 2)), ('cq', comments & (pk == 1)), ('ca', comments & (pk == 2))]:
            add('in_' + name, h.sum(mask))
            add('in_' + name + '_rate', ratio(h.sum(mask), self.nq if name.endswith('q') else self.na))
        add('in_unanswered', self.nq - self.data['in_ans_posts'])
        add('in_unaccepted', self.nq - self.data['ac_accept_n'])
        add('in_accept_rate', ratio(self.data['ac_accept_n'], self.data['in_ans_posts']))
