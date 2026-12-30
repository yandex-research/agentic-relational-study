"""Frozen database and features. No query table is used in this module."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path('/input/relbench/rel-event')
DAY = pd.Timedelta(days=1)
WEEK = 7 * DAY
TEST = pd.Timestamp('2012-11-29')
VAL = pd.Timestamp('2012-11-21')


def count(users, length, weights=None):
    return np.bincount(users, weights, minlength=length).astype(np.float64)


def minimum(users, values, n):
    result = np.full(n, 300.0)
    np.minimum.at(result, users, values)
    return result


def maximum(users, values, n):
    result = np.zeros(n)
    np.maximum.at(result, users, values)
    return result


def days(delta):
    return delta.dt.total_seconds().to_numpy() / 86400


def profile(u, degree, edges):
    """One row per user. Graph statistics refer to the frozen DB, not a task batch."""
    location = u.location.fillna('').str.lower()
    ind = (u.locale == 'id_ID') | location.str.contains(
        'medan|yogya|jogja|djokja|jokja|indonesia|jakarta|surabaya|bandung|bekasi|purwokerto')
    kh = location.str.contains('phnom|phnum|cambodia|sihanou')
    year = u.birthyear.clip(lower=1940, upper=1999)
    male = (u.gender == 'male').astype(float)
    # Broad markets. The geographic coverage of the application changes a lot
    # over time, and both invitation density and propensity to RSVP vary by market.
    market = np.select([
        location.str.contains('medan'), location.str.contains('yogya|jogja|djokja|jokja'),
        ind, kh, location.str.contains('mauritius'), location.str.contains('georgia|tbilisi'),
        location.str.contains('dominican|domingo')], np.arange(7), default=7)

    n = len(u)
    g = csr_matrix((np.ones(len(edges)), (edges.src.to_numpy(), edges.dst.to_numpy())),
                   shape=(n, n))
    g = g.maximum(g.T)
    src, dst = g.nonzero()
    friends = np.asarray(g.sum(axis=1)).ravel()
    triangles = np.asarray(g.multiply(g @ g).sum(axis=1)).ravel()
    denom = np.maximum(1, friends)
    return pd.DataFrame({
        'u_id': ind, 'u_kh': kh, 'u_west': (u.timezone < 0) & ~ind & ~kh,
        'u_region': market, 'u_idlang': u.locale == 'id_ID',
        'u_en': u.locale.str.startswith('en'), 'u_year': year, 'u_male': male,
        'u_locn': u.location.map(u.location.value_counts(dropna=False)),
        'u_degree': degree, 's_fn': friends, 'a_tri': triangles,
        'a_clust': triangles / np.maximum(friends * (friends - 1), 1),
        'a_minfr': minimum(src, friends[dst], n), 'a_hub': maximum(src, friends[dst], n),
        'a_degfrac': (g @ np.log1p(degree)) / denom - np.log1p(degree) * (friends > 0),
        's_frmale': (g @ male.to_numpy()) / denom,
        's_fryear': (g @ year.fillna(1988).to_numpy()) / denom,
    }, dtype=np.float64), g


class FrozenDB:
    def __init__(self, cutoff):
        self.cutoff = pd.Timestamp(cutoff)
        assert self.cutoff <= TEST
        p = ROOT / 'db'
        u = pd.read_parquet(p / 'users.parquet')
        u = u[u.joinedAt <= self.cutoff].sort_values('user_id').reset_index(drop=True)
        n = self.n = len(u)
        # RelBench reindexed the primary keys chronologically.
        assert np.array_equal(u.user_id.to_numpy(), np.arange(n))
        self.joined = u.joinedAt
        last = self.cutoff.strftime('%Y-%m-%d %H:%M:%S')
        with duckdb.connect(config={'threads': 4}) as con:
            # The full number of friends includes edges with a null friend key;
            # topology can only use edges with both endpoints in the user table.
            totals = con.sql(f'''
                select "user" as src, count(*) as degree
                from '{p}/user_friends.parquet' where "user" < {n} group by src
            ''').df()
            degree = np.zeros(n)
            degree[totals.src] = totals.degree
            edges = con.sql(f'''
                select "user" as src, friend as dst from '{p}/user_friends.parquet'
                where "user" < {n} and friend < {n} order by src, dst
            ''').df()
            self.static, self.graph = profile(u, degree, edges)
            self.host = con.sql(f'''
                select user_id as uid, start_time as dt from '{p}/events.parquet'
                where user_id < {n} and start_time <= timestamp '{last}'
            ''').df()
            self.interest = con.sql(f'''
                select "user" as uid, "timestamp" as dt, invited, interested
                from '{p}/event_interest.parquet'
                where "user" < {n} and "timestamp" <= timestamp '{last}'
            ''').df()
            # Null user keys are very common. Use them for event size and the
            # event's decision mix, but never combine them into a synthetic user.
            self.rsvp = con.sql(f'''
                with past as (
                    select user_id as uid, event as eid, start_time as dt, status
                    from '{p}/event_attendees.parquet' where start_time <= timestamp '{last}'
                ), popularity as (
                    select eid, dt, count(*) as audience,
                      count(*) filter(status in ('yes','maybe')) as affirmative,
                      count(*) filter(status='no') as declines,
                      count(*) filter(uid < {n}) as linked,
                      count(*) filter(uid < {n} and status in ('yes','maybe')) as linked_pos
                    from past group by eid, dt
                )
                select * from past join popularity using(eid, dt) where uid < {n}
                order by dt, eid, uid, status
            ''').df()
        for status in ('yes', 'maybe', 'no', 'invited'):
            self.rsvp[status] = (self.rsvp.status == status).astype(float)
        self.rsvp['pos'] = self.rsvp.yes + self.rsvp.maybe

    def labels(self, origin):
        """Only historical training windows, inclusive on the right as in the task."""
        assert origin + WEEK <= self.cutoff
        a = self.rsvp
        rows = a[(a.dt > origin) & (a.dt <= origin + WEEK)]
        return rows.groupby('uid').pos.agg(['sum', 'size'])

    def features(self, origin, take=None):
        """Dynamic features up to `origin`, plus profiles known by self.cutoff.

        `take` only slices the independent outputs of training feature computation.
        For inference this always constructs all rows in the users table.
        """
        assert origin <= self.cutoff
        n = self.n
        if take is None:
            take = np.arange(n)
        out = {c: self.static[c].to_numpy()[take] for c in self.static}

        def put(name, value):
            out[name] = np.asarray(value)[take]

        age = days(origin - self.joined)
        put('u_age', age)
        hosts = self.host[self.host.dt <= origin]
        made = count(hosts.uid, n)
        put('u_made', made)
        put('s_frmade', self.graph @ (made > 0))
        ir = self.interest[self.interest.dt <= origin]
        ni = count(ir.uid, n)
        ii = count(ir.uid, n, ir.invited)
        ri = minimum(ir.uid, days(origin - ir.dt), n)
        put('i_n', ni)
        put('i_inv', ii)
        put('i_yes', count(ir.uid, n, ir.interested))
        put('i_rec', ri)
        put('i_ir', ii / (1 + ni))
        put('j_noi', (ni > 0) & (ii == 0))
        put('j_recentact', np.exp(-ri / 10) * (ii == 0))
        put('j_recentinv', np.exp(-ri / 10) * (ii > 0))
        put('j_invno', count(ir.uid, n, (ir.invited > 0) & (ir.interested == 0)))

        a = self.rsvp[self.rsvp.dt <= origin]
        uid = a.uid.to_numpy()
        lag = days(origin - a.dt)
        yes, maybe, no, inv, pos = (a[k].to_numpy() for k in ['yes', 'maybe', 'no', 'invited', 'pos'])

        def total(weight=None):
            return count(uid, n, weight)

        last_mask = ~a.uid.duplicated(keep='last').to_numpy()

        def last_value(value):
            result = np.full(n, np.nan)
            result[uid[last_mask]] = np.asarray(value)[last_mask]
            return result

        def since(flag):
            return minimum(uid[flag], lag[flag], n)

        N, B, I = total(), total(pos), total(inv)
        put('h_n', N)
        put('h_b', B)
        put('h_neg', N - B)
        put('h_yes', total(yes))
        put('h_may', total(maybe))
        put('h_no', total(no))
        put('h_inv', I)
        put('h_r1', (B + .25) / (N + 1))
        put('h_yesr', total(yes) / (N + 1))
        put('h_mayr', total(maybe) / (N + 1))
        put('t_replyrate', (N - I + .2) / (N + 1))
        put('t_b_reply', (B + .5) / (N - I + 1))
        put('h_rec', minimum(uid, lag, n))
        put('h_recb', since(pos > 0))
        put('t_recinv', since(inv > 0))
        put('h_last', last_value(2 * yes + maybe - no))
        old = maximum(uid, lag, n)
        put('h_old', old)
        put('t_ab', B / (2 + old // 7))
        put('d_neari', total(inv * (np.abs(age[uid] - lag) < 5)))

        # Count active weeks and weeks with at least one affirmative RSVP.
        # The bins are aligned to the prediction time, not ISO calendar weeks.
        wg = a.groupby(['uid', (lag // 7).astype(int)], sort=False).pos
        weeks = wg.agg(['sum', 'size'])
        users, k = weeks.index.get_level_values(0).to_numpy(), weeks.index.get_level_values(1).to_numpy()
        wb = weeks['sum'].to_numpy()
        W, P = count(users, n), count(users, n, wb > 0)
        put('h_w', W)
        put('h_p', P)
        put('h_q', W - P)
        put('h_wr1', (P + .25) / (W + 1))
        put('h_wavg', B / (W + 1))
        put('h_wn', N / (W + 1))
        put('h_wmax', maximum(users, wb, n))
        put('t_big', count(users, n, wb >= 2))
        put('t_high', count(users, n, wb >= 3))
        put('t_lastwn', last_value(wg.transform('size')))
        put('t_14w', count(users, n, k < 2))
        put('t_28p', count(users, n, (k < 4) * (wb > 0)))
        ew = np.exp2(-k / 2)
        nw, pw = count(users, n, ew), count(users, n, ew * (wb > 0))
        put('t_ew', nw)
        put('t_ep', pw)
        put('t_ewr', (pw + .25) / (nw + 1))

        rank = a.groupby('uid').cumcount(ascending=False).to_numpy()
        decay = np.exp2(-lag / 14)
        for prefix, weight in [('h_7', lag < 7), ('t_14', lag < 14), ('h_28', lag < 28),
                               ('h_e', decay), ('d_d', np.exp2(-lag / 6)),
                               ('d_rn', np.exp2(-rank / 5)), ('d_last3', rank < 3)]:
            nn, bb = total(weight), total(weight * pos)
            put(prefix + 'r', (bb + (.3 if prefix == 'd_d' else .25)) / (nn + 1))
            if prefix in ('h_7', 'h_28', 'h_e'):
                put(prefix + 'b', bb)
                put(prefix + 'neg', nn - bb)
        for key, status in [('i', inv), ('a', no), ('m', maybe), ('v', yes)]:
            put('t_e' + key, total(decay * status))

        # Characteristics of prior events, especially invitations to very
        # large events with a low fraction of affirmative responses.
        size = a.audience.to_numpy()
        rate = a.affirmative.to_numpy() / size
        den = np.maximum(N, 1)
        put('e_size', total(size) / den)
        put('e_k', total(a.linked.to_numpy() - 1) / den)
        put('v_atr', total(rate) / den)
        put('v_atrlast', last_value(rate))
        put('v_atri', total(rate * (1 - pos)) / np.maximum(N - B, 1))
        put('v_decl', total(a.declines.to_numpy() / size) / den)
        put('v_lvlast', last_value(np.log1p(size)))
        put('v_lvb', total(np.log1p(size) * pos) / np.maximum(B, 1))
        put('v_promoter', total((size >= 3500) & (rate < .03)) / den)
        # Unexpected negatives at otherwise well-attended events.
        peer_rate = (a.linked_pos.to_numpy() - pos + 3 * rate) / (a.linked.to_numpy() + 2)
        put('v_selfnor', total(np.exp2(-lag / 18) * (1 - pos) * peer_rate))
        return pd.DataFrame(out, index=pd.Index(take, name='user'), dtype='float32')

    def training(self):
        # Three staggered weekly grids. All seven-day response windows are
        # entirely in the frozen history. Use the same user table for all of
        # them; some RSVP histories pre-date the user's app registration.
        frames = []
        for t in pd.date_range('2012-07-11', self.cutoff - WEEK, freq='D'):
            delta = (self.cutoff - t).days
            if delta % 7 not in (0, 2, 5):
                continue
            y = self.labels(t)
            x = self.features(t, take=y.index.to_numpy())
            x['days_ago'] = delta
            x['target'] = y['sum'].to_numpy().astype(int)
            x['total'] = y['size'].to_numpy().astype(int)
            frames.append(x)
        return pd.concat(frames, ignore_index=True)
