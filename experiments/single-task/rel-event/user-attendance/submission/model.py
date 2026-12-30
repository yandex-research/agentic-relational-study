"""Ordinal logistic models with a domain log-odds offset and ridge corrections."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit


@dataclass(frozen=True)
class Component:
    basis: str
    c: float  # inverse ridge strength
    retention: float  # coverage augmentation, described in thin()
    focus: float = 0.0  # shift training weight to users with past positive RSVPs
    half_life: float = 0.0  # optional training recency weighting, days


# Small C's (strong shrinkage) matter on these relatively few, correlated weeks.
# Give more weight to the smaller model at the main decision boundary.
ANY = [
    (.35, Component('profile', .0025, .86, .75)),
    (.35, Component('profile', .0008, .82, .50)),
    (.15, Component('context', .0080, .80, .25, 50)),
    (.15, Component('context', .0008, .82, .50)),
]
TAIL = [
    (.5, Component('profile', .01, .8, half_life=50)),
    (.5, Component('history', .01, .8)),
]


def matrix(columns):
    result = np.column_stack(columns).astype(np.float64, copy=False)
    # Missing last-event variables (no history) have a separate history flag.
    result[np.isnan(result)] = 0.
    assert np.isfinite(result).all()
    return result


def history_terms(x):
    l = np.log1p
    n, b = x.h_n, x.h_b
    return [
        np.log(b + .4), np.log(x.h_neg + .65), l(n), np.log(x.h_inv + .6),
        l(x.h_no), l(x.h_yes), l(x.h_may), np.log(x.h_p + .4), np.log(x.h_q + .65),
        n > 0, b > 0, x.h_r1 * 2, x.h_wr1 * 2,
        # Shorter windows, exponentially decayed and active-week evidence.
        l(x.h_eb), l(x.t_ei), l(x.t_ea), l(x.t_ep), l(x.t_ew - x.t_ep),
        .6 * l(x.h_7b), .6 * l(x.h_7neg), l(x.h_28b), l(x.h_28neg),
        x.h_er * 2, x.t_ewr * 2, x.t_14r, x.h_28r, x.h_7r, x.h_last / 2,
        -l(x.h_rec.clip(0, 100) / 7), -l(x.h_recb.clip(0, 100) / 7),
        l(x.t_recinv.clip(0, 100) / 7), l(x.h_old / 7), l(x.t_ab),
        l(x.h_wavg), l(x.h_wmax), l(x.t_big), x.h_7b > 0,
        l(x.t_14w), l(x.t_28p),
    ]


def profile_terms(x):
    l = np.log1p
    sex = x.u_male - .5
    year = (x.u_year.fillna(1989).clip(1970, 1998) - 1990) / 10
    friends = np.log((x.u_degree + 150) / 950)
    linked = np.log((x.s_fn + 3) / 8)
    age = l(x.u_age.clip(0, 100) / 10) - 1
    active = (x.h_n > 0).astype(float)
    positive = (x.h_b > 0).astype(float)
    mauritius = (x.u_region == 4).astype(float)
    app = (x.i_n > 0).astype(float)
    invited = (x.i_inv > 0).astype(float)
    terms = [
        friends, linked, (x.u_degree > 4000) * .7, sex * 2, year, abs(year),
        app * 1.5, invited * 1.5, l(x.i_yes), l(x.i_inv), np.exp(-x.i_rec / 10),
        l(x.u_made), l(x.u_locn) / 5, x.u_west, x.u_kh, x.u_id, mauritius,
        x.u_region == 6, x.u_region == 0, x.u_region == 1, x.u_en, x.u_idlang, age,
    ]
    # Partially pool different markets and cold/warm users instead of doing
    # independent fits. Feature scales also set the relative regularization.
    for market in [x.u_west, x.u_id, x.u_kh, mauritius]:
        terms.extend(market * v for v in [sex * 2, friends, linked, year,
                     l(x.h_n) / 3, positive, active, x.h_r1 * 2])
    for mask in [active, positive]:
        terms.extend(mask * v for v in [sex * 1.5, friends, linked, year,
                     l(x.u_made), age, app * 1.3, invited * 1.3])
    terms.extend([x.u_id * year * sex, sex * friends, sex * linked, year * friends])
    return terms


def context_terms(x):
    """Extra basis for event context, short bursts and neighborhood structure."""
    n, b, inv = x.h_n, x.h_b, x.h_inv
    active, pos = n > 0, b > 0
    l = np.log1p
    recent = np.exp(-x.h_recb / 8)
    got_invite = (x.i_inv > 0).astype(float)
    terms = [
        n == 1, b == 1, inv == 0, x.h_no > 0, n > 5, l(n / 15), l(b / 5),
        l(x.h_wn), l(x.t_lastwn), x.h_last == 2, x.h_last == 1, x.h_last == -1,
        x.t_b_reply, x.h_mayr, x.h_yesr, x.t_replyrate, recent,
        np.exp(-x.t_recinv / 14), np.exp(-x.h_rec / 5), x.d_dr, x.d_rnr, x.d_last3r,
        l(x.t_em), l(x.t_ev), l(x.d_neari), x.u_age < 0, np.exp(-x.u_age.clip(lower=0) / 7),
        l(x.u_made), (np.log(.02 + x.v_atr) + 2) * active,
        (np.log(.02 + x.v_atrlast) + 2) * active, (np.log(.02 + x.v_atri) + 2) * (n > b),
        (np.log(.025 + x.v_decl) + 3) * active, l(x.e_size) - 7 * active, l(x.e_k) - 2 * active,
        x.v_lvlast - 7 * active, x.v_lvb - 7 * pos, x.v_promoter, l(x.v_selfnor),
        x.j_recentact * 2, x.j_recentinv * 2, x.j_noi * 2, got_invite * 1.5,
        x.j_noi * x.u_west * 2, x.j_noi * x.u_id * 2, x.j_noi * (n == 0) * 2,
        got_invite * (n == 0), l(x.j_invno), x.i_ir * 2,
        x.s_fn == 0, x.a_clust * 2, l(x.a_tri) * .4, x.a_degfrac, l(x.a_minfr),
        l(x.a_hub) * .5, (x.s_fryear - 1989 * (x.s_fn > 0)) / 10,
        (x.s_frmale - .5) * (x.s_fn > 0), l(x.s_frmade),
    ]
    for market in [x.u_west, x.u_id, x.u_kh]:
        terms.extend(.8 * market * v for v in [x.h_er, x.h_wr1, x.h_mayr,
                     l(b) * .6, l(inv) * .45, l(x.h_no) * .6, recent, (n == 1) & pos, l(x.h_wn)])
    return terms


def any_offset(x):
    """Heuristic prior on log odds, not a feature fitted to the query set.

    Use a blend of per-event and weekly evidence, with pseudo-counts so one
    observation is not decisive. An explicit decline also shows engagement:
    it has less negative weight than a silent invite. A larger volume of
    responses gives more chances of at least one success in a week.
    """
    l = np.log1p
    n, b = x.h_n, x.h_b
    p, q = x.h_p, x.h_q  # active weeks with/without an affirmative response
    ratio = (.6 * (l(b / .52) - l((x.h_inv + .50 * x.h_no) / .80))
             + .33 * (l(p / .55) - l(q / .80)) + .17 * l(b) + .075 * l(n) - .90)
    event_heavy = (.76 * (l(b / .58) - l((x.h_inv + .56 * x.h_no) / .77))
                   + .21 * (l(p / .61) - l(q / .82)) + .26 * l(b) + .03 * l(n) - .87)
    # Interest activity without invitation is evidence for voluntary attendance.
    # Reduce reliance on this proxy as more direct RSVP observations accumulate.
    app = (x.j_noi * (.7 + .3 * x.u_west - .4 * x.u_id) / np.sqrt(1 + n / 6)
           - .42 * (x.i_inv > 0) / np.sqrt(1 + n / 5))
    recent = .55 * np.exp(-x.h_recb / 10) - .22 * (b > 0) - .14 * np.exp(-x.t_recinv / 14)
    # Broad tendencies in the historical cohorts: in particular, many friends
    # can mean exposure to bulk invitations, not necessarily going to events.
    sex = x.u_male - .5
    profile = (-.18 * x.u_west * (b > 0) + .16 * (x.u_region == 4) + .15 * x.u_id
               - .12 * x.u_kh + .5 * sex * x.u_id + .1 * sex * (1 - x.u_west))
    profile -= .25 * np.log((x.u_degree + 150) / 900) * (.9 + .5*x.u_kh - .4*x.u_id - .55*(n > 0))
    profile += .17 * np.log((x.s_fn + 3) / 8) * (2 * (n > 0) - 1)
    profile += .10 * (x.u_year.fillna(1990) - 1990).clip(-12, 10) / 6
    profile -= .20 * l(x.u_age.clip(0, 200) / 35)
    return ((ratio + event_heavy) / 2 + app + recent + profile).to_numpy()


def design(x):
    # All transformations are row-local; no quantiles, means or scaling
    # parameters are estimated from the rows being scored.
    x = x.astype(np.float64, copy=False)
    h = history_terms(x)
    p = h + profile_terms(x)
    designs = {'history': matrix(h + [np.log1p(x.t_high)]),
               'profile': matrix(p), 'context': matrix(p + context_terms(x))}
    tail = (np.log(x.h_b + .1) - .5 * np.log1p(x.h_neg) - .45 * np.log1p(x.h_w)).to_numpy()
    offsets = {1: any_offset(x), 2: tail - 1.6, 3: tail - 2.35}
    return designs, offsets


def thin(target, total, k, retention):
    """Exact expected training labels/weights under random event subsampling.

    The number of recorded events varies greatly by week. To simulate thinner
    coverage, retain each event with probability r. A training row survives
    if at least one RSVP is retained, and reaches threshold k if at least k
    of the positive responses are retained. The second event implies the first.
    `total` and `target` are strictly training labels, never input features.
    """
    r = retention
    survive = 1 - (1 - r) ** total
    # P(Binomial(target, r) >= k) for k = 1, 2, 3
    mass = (1 - r) ** target
    hit = 1 - mass
    for j in range(1, k):
        mass = mass * (target - j + 1) * r / (j * (1 - r))
        hit -= mass
    return np.clip(hit / survive, 0., 1.), survive


def fit(X, y, offset, weights, c):
    """Newton iterations for weighted Bernoulli log loss + L2; free intercept."""
    X = np.ascontiguousarray(np.column_stack([np.ones(len(X)), X]))
    penalty = np.full(X.shape[1], 1. / c)
    penalty[0] = 1e-4
    beta = np.zeros(X.shape[1])
    for _ in range(20):
        p = expit(X @ beta + offset)
        grad = X.T @ (weights * (p - y)) + penalty * beta
        hessian = (X.T * (weights * p * (1 - p))) @ X
        hessian.flat[::hessian.shape[1] + 1] += penalty
        delta = np.linalg.solve(hessian, grad)
        beta -= delta
        if np.max(np.abs(delta)) < 1e-6:
            break
    return beta


def predict(train: pd.DataFrame, users: pd.DataFrame):
    X, offset = design(train)
    V, test_offset = design(users)
    outcomes = train.target.to_numpy()
    total = train.total.to_numpy()
    # Normalise for the three (overlapping) seven-day grids. Historical
    # behavior prior to app registration still carries information.
    weight = np.where(train.u_age < 0, .9, 1.) / 3
    warm = train.h_b.to_numpy() > 0
    tails = []
    for k in (1, 2, 3):
        prob = np.zeros(len(users))
        for share, spec in (ANY if k == 1 else TAIL):
            target, keep = thin(outcomes, total, k, spec.retention)
            w = weight * keep * np.where(warm, 1 + .30 * spec.focus, 1 - .75 * spec.focus)
            if spec.half_life:
                recency = np.exp2(-train.days_ago.to_numpy() / spec.half_life)
                w *= recency / recency.mean()
            beta = fit(X[spec.basis], target, offset[k], w, spec.c)
            prob += share * expit(V[spec.basis] @ beta[1:] + beta[0] + test_offset[k])
        tails.append(prob)
    # MAE calls for a median, not a rounded expectation. Enforce nested tails.
    tails = np.minimum.accumulate(np.stack(tails), axis=0)
    assert np.isfinite(tails).all()
    return (tails >= .50).sum(axis=0).astype(np.float64)
