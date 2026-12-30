"""Additional lifecycle, community and account features."""
import numpy as np
from features import as_np, delta, changes


def extra(x, db):
    g = x.data
    add = x.add
    e, h = db.events, x.eng
    # Discrete lifecycle stages that the log-continuous features can blur.
    net_new = g['reg_net_gap'] <= 0
    guest = g['reg_zero'] > 0
    reg_gap = g['reg_gap']
    start = np.select([guest, reg_gap < 0, reg_gap < 1 / 24, reg_gap < 1, reg_gap < 30], [0, 1, 2, 3, 4], 5)
    add('ex_guest_net', guest & ~net_new)
    add('ex_direct_signup', ~guest & net_new)
    add('ex_sitejoin', start)
    add('ex_delayed', reg_gap > 1)
    add('ex_exact', guest & net_new)
    add('ex_established', g['reg_net_gap'] > 30)
    add('ex_delayed_first', g['reg_net_first'] > 30)
    add('ex_registered_first', reg_gap > 1 / 1440)
    add('ex_first_age', (1 + g['reg_net_gap']) / (g['reg_age'] + 2))
    add('ex_agegap', np.maximum(0, (g['reg_net_first'] - np.maximum(0, reg_gap))))
    status = g['pr_bio_status']
    log_age = np.log1p(np.maximum(0, h.ago))
    add('ex_initbio', status == 2)
    add('ex_prevbio', status == 1)
    add('ex_bio_change', (status == 1) | (status == 2))
    add('ex_bio_start', (status == 2) * log_age)
    add('ex_bio_update', (status == 1) * log_age)
    add('ex_bio_after', (g['b_Autobiographer_delay'] > 2) & (status > 0))
    add('ex_bio_gap', np.where(g['b_Autobiographer'] >= 0, g['reg_age'] - g['b_Autobiographer'], 0))
    add('ex_secure', log_age * g['pr_https'])
    add('ex_change', g['pr_complete'] * log_age)
    add('ex_profile', ((g['pr_name_stat'] > 0) | (g['pr_about_stat'] > 0)).astype(int))
    add('ex_informed_early', (g['b_Informed_has'] > 0) & (g['b_Informed_delay'] < .1))
    add('ex_support_late', (g['b_Supporter_delay'] > 7))
    add('ex_support_change', (g['b_Supporter'] >= 0) & (g['b_Supporter'] + 1 < h.ago))
    add('ex_scholar_late', (g['b_Scholar_delay'] > 7))
    add('ex_clicks', sum((g['b_' + n] >= 0).astype(int) for n in ('Editor', 'Supporter', 'Informed', 'Critic', 'Scholar', 'Autobiographer')))
    # Features for modeling infrequent renewal vs an extended single session.
    thread = x.th
    act = x.history(db.actions)
    for tag, a in [('thread', thread), ('event', h), ('act', act)]:
        def put(name, value): add('ex_' + tag + '_' + name, value)
        gap = delta(a.u, a.t)
        visits = a.sum(gap > 3) + 1
        many = a.sum(gap > 30) + 1
        put('once', a.n == 1)
        put('streak', a.span() < 1)
        put('sessions', visits)
        put('eff_freq', many / (a.ago + 91))
        put('once_gone', (visits == 1) * log_age)
        put('rate', np.log1p(visits) / (a.oldest() + 91))
        put('log_elapsed', (a.ago + 3) / (a.span() + 30)**.6)
        put('wait_rate', (a.ago + 7) * np.sqrt(visits) / (a.oldest() + 10)**.7)
        put('avg_interval', (a.span() + 10) / many)
        put('season', a.sum(changes(a.u, np.floor(a.t / 91))))
        put('start_variation', a.first(gap, lag=1))
        put('first_week', a.n - a.after(a.first(a.t) + 7))
        put('revisited', a.after(a.first(a.t) + 30))
        put('ret_year', a.after(a.first(a.t) + 365))
        put('duration_per_gap', a.span() / np.maximum(1, a.max(gap)))
        put('rel_age', (a.ago + 91) / (a.oldest() + 91))
    # Extended activity in a question vs new participation on the site.
    kind = as_np(e, 'kind')
    user = h.u
    own = as_np(e, 'asker') == user
    author = as_np(e, 'author') == user
    away = (~author & ~own) | ((kind == 2) & ~own)
    qt = e['qt'].to_numpy()
    delay = h.t - qt
    for name, m in [('follow', own & (delay > 1)), ('elsewhere', away & (delay > 30)),
                   ('starter', (kind == 1) | away), ('responder', ~own & (delay <= 3))]:
        h.sliced(m).basic('ex_' + name)
    for n, m in [('q', kind == 1), ('a', kind == 2), ('c', kind == 4)]:
        r = h.sliced(m)
        add('ex_' + n + '_age', np.where(r.n > 0, r.ago - h.ago, -1))
        add('ex_' + n + '_site', np.where(r.n > 0, r.oldest() - h.oldest(), 0))
        add('ex_' + n + '_long', r.sum(delta(r.u, r.t) > 14))
    add('ex_anystart', g['ev_q_n'] > 0)
    add('ex_anyanswer', g['ev_a_n'] > 0)
    add('ex_mixed', (g['ev_a_n'] > 0) & (g['ev_q_n'] > 0))
    add('ex_onlycomments', g['ev_post_n'] == 0)
    add('ex_active', g['reg_age'] - act.oldest())
    add('ex_stay', h.ago - thread.ago)
    add('ex_visits', g['act_days'] - g['evt_days'])
    add('ex_nonpost', g['act_ret7'] - g['evt_ret7'])
    add('ex_other', g['evt_days'] - g['thread_days'])
    # Time-of-year / semester effects.
    for name, t in [('last', h.last(h.t)), ('first', h.first(h.t)), ('date', x.t)]:
        ang = t * 2 * np.pi / 365.25
        for f in [1, 2]:
            add('calendar_' + name + str(f) + '_cos', np.cos(f * ang))
            add('calendar_' + name + str(f) + '_sin', np.sin(f * ang))
