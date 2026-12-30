"""A special case of the launch prior: month-start reading promotions.

Some imprints have big 'Kindle First' launches right at the start of a
month. Even the first verified reviews can be a powerful signal then. Learn
which catalog neighborhoods have had such promotions in this history, and
estimate the scale from comparable historical releases. No specific title or
product ID is hardcoded.
"""
import numpy as np
import pandas as pd
from data import reviews, day, START
from meta import metadata
from moretext import more_text


def promotion_prior(t):
    m, _ = metadata()
    r = reviews(t)
    p = r['p'].to_numpy()
    d = r['day'].to_numpy()
    mention = more_text()['first'].to_numpy()[:len(d)]
    first = np.full(len(m), t+1, dtype=np.int32)
    np.minimum.at(first, p, d)
    age = d-first[p]
    def count(w):
        return np.bincount(p, weights=w, minlength=len(m))
    intro = count(age < 91)
    promos = count(mention*(age < 45))
    active = (promos >= 4) & (intro >= 100) & (first >= day('2013-10-01'))
    # Neighborhoods in the product catalog proxy the publishing imprint.
    support = pd.Series(active).rolling(401, center=True, min_periods=1).sum().to_numpy() - active
    verified = count(r['verified'].to_numpy()*(age < 3))
    n = count(age < 3)
    on_launch = count(mention*(age < 3))
    dom = (START + pd.to_timedelta(first, unit='D')).day.to_numpy()
    profile = (m.page.to_numpy() > 0) & (m.near_fiction.to_numpy() > .58) & (m.price.to_numpy() <= 15)
    # Use completed earlier launches to set the initial scale. Only apply
    # this rule before the regular trajectory predictor has much to go on.
    good = (verified >= .5*n) & (n > 0) & profile
    tagged = (on_launch > 0) & (dom <= 3)
    probable = (support >= 2) & (dom == 1)
    prior = good & (tagged | probable) & (first <= t-91) & (first >= day('2013-11-01'))
    out = np.zeros(len(m))
    if np.sum(prior) >= 8:
        scale = np.median(intro[prior])
        launch = good & (first >= t-3) & (first <= t)
        out[launch & probable] = .8 * scale
        out[launch & tagged] = scale
    return out
