"""Empirical-Bayes RSVP scoring model. No evaluation queries are used here."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, gammaln, digamma

from population import Opportunity, Population


HALF_LIVES = (14, 21, 35, 60)
MIXTURE = (.2, .3, .3, .2)
PROFILE_L2 = 60.


def fit_beta_binomial(X, y, failures):
    """Logistic mean parameter and a common concentration for a Beta prior.

    Estimate by penalized marginal likelihood on historical counts. Unlike
    ordinary event-level logistic regression, a single prolific partygoer
    with hundreds of invitations will not dominate this fit.
    """
    X = np.ascontiguousarray(X, dtype=float)
    penalty = np.r_[np.full(X.shape[1], PROFILE_L2), 1., 1.]

    def objective(theta):
        lin = X @ theta[:-2] + theta[-2]
        precision = np.exp(theta[-1])
        rate = expit(lin)
        a, b = precision*rate, precision*expit(-lin)
        ll = np.sum(gammaln(a+y)-gammaln(a) + gammaln(b+failures)-gammaln(b)
                    + gammaln(precision)-gammaln(precision+y+failures))
        da = digamma(a+y) - digamma(a)
        db = digamma(b+failures) - digamma(b)
        dc = digamma(precision) - digamma(precision+y+failures)
        dl = (da-db)*a*(1.-rate)
        grad = np.r_[dl @ X, dl.sum(), np.sum(da*a + db*b + dc*precision)]
        return -ll + .5*np.dot(theta**2, penalty), -grad + penalty*theta

    result = minimize(objective, np.r_[np.zeros(X.shape[1]), -1., 0.], jac=True,
                      method='L-BFGS-B', bounds=[(None, None)]*(X.shape[1]+1)+[(-6, 8)],
                      options={'maxiter': 100, 'ftol': 5e-9})
    beta = result.x
    assert np.isfinite(beta).all()
    return X @ beta[:-2] + beta[-2]


def profile_logits(p, area, zone):
    """Population response prior conditional on profile, network and market."""
    active = p.active
    g, nf = p.graph, p.known
    pos, neg = p.positives, p.negatives
    u = p.db.users
    male = u.gender.eq('male').to_numpy(float)
    age = np.clip(p.age, 16., 45.)
    log = np.log1p

    def avg(v):
        return (g @ v)/np.maximum(1., nf)

    def neighbor(v):
        return np.where(nf > 0, avg(v), np.nan)

    X = pd.DataFrame(dict(
        age=np.minimum(age, 44), teen=p.age <= 19, male=male,
        duration=log(p.since_join), degree=np.log(p.degree), known=log(nf),
        coverage=np.log((nf+1)/(p.degree+100)), isolated=nf == 0,
        locale=u.locale.eq('en_US').to_numpy(), created=log(p.hosted),
        viewed=log(p.interests), invited=log(p.invites),
        friend_age=neighbor(np.where(np.isnan(age), 26., age)),
        friend_male=neighbor(male), friend_time=neighbor(log(p.since_join)),
        friend_known=neighbor(log(nf)), friend_degree=neighbor(np.log(p.degree)),
        friend_pos=log(g @ (pos > 0)), friend_neg=log(g @ (neg > 0)),
        friend_views=log(g @ log(p.interests)), friend_avg_p=avg(log(pos)),
        friend_avg_n=avg(log(neg)), friend_rate=(g @ pos+1)/(g @ p.total+5),
        region_rate=area['rate'], region_freq=area['freq'], tz_rate=zone['rate'],
        tz_repeat=zone['mult'], tz_count=log(zone['count']),
        negative_volume=log(area['avg_n']), positive_volume=log(area['avg_p']),
        region_growth=area['growth'], region_active=area['pop'],
        new_friends=avg(p.since_join < 21), signups=area['join'],
    ), dtype=float).iloc[active].copy()
    n_profile = X.shape[1]
    X['log_total'] = np.log(p.total[active])
    X['recency'] = log(p.last[active])
    X['first'] = log(p.first[active])
    X['per_week'] = log(p.total[active]/p.weeks[active])
    X = ((X-X.mean())/X.std().clip(lower=.05)).fillna(0.).clip(-3, 3).to_numpy()

    # Fit both to individual responses and to any positive in an active week.
    prof = X[:, :n_profile]
    per_person = fit_beta_binomial(prof, pos[active], neg[active])
    with_activity = fit_beta_binomial(X, pos[active], neg[active])
    weekly = fit_beta_binomial(prof, p.yes_weeks[active], (p.weeks-p.yes_weeks)[active])
    estimate = np.zeros(p.n)
    estimate[active] = .25*(per_person+1.15) + .5*(with_activity+1.15) + .25*(weekly+.92)
    return estimate


def event_adjustment(p):
    """Credit a positive response more at an event where few others said yes."""
    x, j = p.uid, p.event
    others = np.bincount(j)[j]-1
    others_yes = np.bincount(j, p.pos)[j]-p.pos
    observed = (others_yes+.5)/(others+2.5)
    # Compare against propensity on the participants' *other* events.
    rate = (p.positives[x]-p.pos+.4)/(p.total[x]+1.)
    expected = (np.bincount(j, rate)[j]-rate)/np.maximum(others, 1)
    weight = p.pos * (p.lag < 14) * np.exp2(-p.lag/28.)
    value = -.4*(observed-expected) - .03*(logit(observed)+1.35)
    return p.by_user(weight*value) / np.maximum(1e-8, p.by_user(weight))


def solve_history(p):
    """Estimate the log odds of repeat attendance from the user's event stream."""
    market = Opportunity(p)
    daily = p.uid + p.n*p.lag.astype(int)
    _, inverse = np.unique(daily, return_inverse=True)
    daily_pos = np.bincount(inverse, p.pos)[inverse]
    daily_neg = np.bincount(inverse, 1.-p.pos)[inverse]
    # Some bulk invitations, or multiple RSVPs, occur on the very same day.
    # Interpolate between a distinct-day count and an event count.
    wp = p.pos*(.7+.3/np.maximum(daily_pos, 1.))
    wn = (1.-p.pos)*(.7+.3/np.maximum(daily_neg, 1.)) - .15*p.no
    score = np.zeros(p.n)
    for days, alpha in zip(HALF_LIVES, MIXTURE):
        w = np.exp2(-p.lag/days)
        yes = p.by_user(w*wp)+.13
        other = p.by_user(w*wn)+.90
        weeks = market.weeks(days)*np.exp(-market.trend)
        # For infrequent users the positive:negative ratio matters. For very
        # active ones an extra invite has little effect but the total number
        # of positives still matters (one affirmative RSVP suffices).
        log_odds = (np.log(yes/other) + np.log1p(.60*yes/weeks)
                    + np.log1p(.72*other/weeks))
        score += alpha*log_odds
    w = np.exp2(-p.lag/35.)
    active_days = p.by_user(w/(daily_pos+daily_neg))
    return score, active_days


def context(p, active_days):
    area = p.group_profile(p.region)
    zone = p.group_profile(p.tz)
    prior = profile_logits(p, area, zone)
    log = np.log1p
    known = p.known
    # Size of the two-hop neighborhood, without self.
    second = p.graph @ p.graph
    reach = np.diff(second.indptr) - (second.diagonal() > 0)
    tz_size = zone['count']+1
    location = .125*(np.log(area['rate'].clip(.08, .38)/.16)
                     + np.log(zone['rate'].clip(.08, .38)/.16))
    network = (.16*(np.log((known+1.)/(200.+p.degree))+5.1)
               + .04*(log(reach/(known+1.))-2.))
    demographic = (.08*np.log((tz_size+1500.)/7000.)
                   - .075*np.log(np.where(np.isnan(p.age), 26., p.age)/24.))
    less_history = 3./(3.+active_days)
    # Temper the population effects as personal evidence accumulates.
    profile = (.72+.6*less_history)*(.22*prior+location+demographic+network)
    friend_success = (p.graph @ (p.positives > 0)+1.)/(p.graph @ (p.total > 0)+3.)
    recency = .04*(log(p.recency(p.invited).clip(0, 30)) - log(p.recency(p.pos > 0)))
    before_join = p.by_user(p.lag > p.since_join[p.uid]+5.)/np.maximum(1., p.total)
    engagement = (.08*log(p.hosted) - .15*log(p.invites)
                  + .04*log(p.by_user(p.no*(p.lag < 28)))
                  + .18*(friend_success-.5) + .1*before_join)
    event = (1.3-.6*less_history)*event_adjustment(p)
    return profile, event, recency+engagement


def estimate(snapshot, when):
    """Produce a fixed, indexed table for the entire historical population."""
    p = Population(snapshot, when)
    response, active_days = solve_history(p)
    profile, event, extras = context(p, active_days)
    ix = p.active
    score = response+profile+event+extras
    return pd.DataFrame({
        'score': score[ix], 'history': response[ix], 'profile': profile[ix],
        'event': event[ix], 'extras': extras[ix],
        'positive_rate': p.positives[ix]/p.total[ix],
        'eligible': p.by_user(p.pos*(p.lag < 14))[ix] > 0,
    }, index=pd.Index(ix, name='user'))
