"""Estimate broad local markets in which to pool evidence on invitation rates."""
import numpy as np
import pandas as pd

ON, EAST, SF, LA, AZ, WEST, KH, MED, YOG, ID, DR, MU, GE, OTHER = range(14)
NUM = 14

# High-frequency location strings, including some variants and neighboring towns.
REGEX = {
    ON: 'toronto|ontario|  on$|mississauga|brampton|vaughan|markham|oshawa',
    EAST: '  ny$|new york|quebec|montreal|new jersey|philadelphia|ottawa|  nj$',
    SF: ('san francisco|oakland|bay area|san jose|san mateo|palo alto|san rafael|'
         'berkeley|sunnyvale|menlo park|walnut creek|fremont|santa clara|redwood city|'
         'daly city|mountain view|cupertino'),
    LA: ('los angeles|hollywood|irvine|orange county|torrance|long beach|riverside|'
         'pomona|san diego|san bernardino|tustin|anaheim|pasadena|santa monica|santa ana|'
         'huntington beach|culver city|glendale'),
    AZ: 'arizona|  az$|phoenix|scottsdale',
    KH: 'phnom|phnum|cambodia|reap|sihanou|battambang|penh|kampong|kompong|trabek|kandal',
    MED: 'medan|sumatera utara|tebing tinggi|binjai|sibolga',
    YOG: 'yogy|jogja|djokja|jokja|sleman|bantul|bantoel',
    DR: 'dominican|santo domingo',
    MU: 'mauritius|flacq|port louis|quatre bornes|curepipe|rose hill',
    GE: 'tbilisi|  georgia$',
}


def event_location(ev):
    lat, lng = ev.lat.to_numpy(), ev.lng.to_numpy()

    def box(a, b, x, y):
        return (lat > a) & (lat < b) & (lng > x) & (lng < y)

    def country(c):
        return ev.country.eq(c).to_numpy()

    ee = np.zeros((len(ev), NUM))
    ee[:, ON] = box(42, 45.6, -82, -77)
    ee[:, EAST] = box(35, 47, -77, -67)
    ee[:, SF] = box(36, 39, -124, -120)
    ee[:, LA] = box(32, 35.5, -120, -116)
    ee[:, AZ] = box(31, 35.5, -115, -109)
    ee[:, KH] = country('Cambodia') | box(10, 14, 103, 106)
    ee[:, MED] = box(1.5, 4.5, 97, 100)
    ee[:, YOG] = box(-8.5, -7.2, 109, 111)
    ee[:, DR] = country('Dominican Republic')
    ee[:, MU] = country('Mauritius')
    ee[:, GE] = country('Georgia')
    ee[:, ID] = country('Indonesia') & (ee.sum(axis=1) == 0)
    return ee


def user_location(u):
    tz = u.timezone.to_numpy()
    west = np.isin(tz, [-480, -420])
    east = np.isin(tz, [-300, -240])
    lang = u.locale.str[:2].to_numpy()
    loc, unique = pd.factorize(u.location.fillna('').str.lower())

    def match(expr):
        return unique.str.contains(expr)[loc]

    # Time zone and locale are hints, not constraints. Missing locations
    # are very common in the early English-speaking Ontario cohort.
    prior = np.zeros((len(u), NUM))
    en = lang == 'en'
    prior[:, ON] = 1.7 * (east & u.location.isna().to_numpy() & en) + 0.4 * east
    prior[:, EAST] = 0.7 * east
    prior[:, WEST] = west
    prior[:, LA] = 0.7 * west
    prior[:, ID] = 1.55 * (lang == 'id') + 0.9 * (tz == 420)
    prior[:, KH] = 1.25 * (tz == 420) * en
    prior[:, DR] = 1.5 * (lang == 'es')
    prior[:, MU] = 1.1 * (tz == 240)
    prior[:, GE] = 0.9 * (tz == 240) + 2 * (lang == 'ka') + ((lang == 'ru') & (tz == 240))
    prior[:, OTHER] = 0.5
    for key, pattern in REGEX.items():
        coef = (0.7 + 2.6 * (tz <= -210)) if key in (SF, LA) else 3.5
        prior[:, key] += match(pattern) * coef
    rest = match('indonesia|karta|bandung|bekasi|surabaya|purwokerto|semarang|jombang|jawa timur')
    prior[:, ID] += 1.6 * rest * (prior[:, [MED, YOG]].max(axis=1) < 3)
    prior[:, EAST] += 2 * match('ottawa')
    prior[:, LA] += match('california|  ca$') * west
    prior[:, ON] += 0.6 * match('toronto')
    return prior


def market(s, audience):
    """Transfer location evidence over friendships and event participation.

    An event with unknown city can pick up a location from its audience;
    users attending similar sets of events can end up in the same market
    even if they have no profile information.
    """
    def norm(x, alpha=0.):
        return x / (x.sum(axis=1, keepdims=True) + alpha + 1.e-8)

    prior = user_location(s.u)
    ev = event_location(s.ev)
    prob = norm(prior ** 3)
    for _ in range(3):
        adj = s.fr @ prob
        events = ev + 0.7 * norm(audience.T @ prob, 1.)
        hist = audience @ events
        scores = prior + 5. * norm(adj, 3.) + 6. * norm(hist, 2.)
        prob = norm(scores ** 3)
    return prob.argmax(axis=1)
