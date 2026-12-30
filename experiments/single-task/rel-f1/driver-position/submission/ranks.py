"""Probability model for a block of races, including unclassified drivers."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri, softmax

from forecast import clip


@dataclass(frozen=True)
class Environment:
    last_size: float
    retirement: float
    trend: float
    beta: float
    expansion: bool

    @classmethod
    def fit(cls, r, origin):
        years = r.groupby('year').agg(dnf=('dnf', 'mean'), n=('size', 'mean'))
        last = years.dnf.to_numpy()
        d = np.dot(last[-3:], [.10, .25, .65])
        trend = np.polyfit(np.arange(6), last[-6:], 1)[0]

        # Fit how retirement risk varies with speed in the recent era.
        # Logistic model on a season's grid strength, offset for era,
        # regularized toward a moderate effect.
        x = r.loc[r.year >= origin - 10]
        speed = -ndtri(x.groupby(['year', 'driverId']).qual.transform('mean').to_numpy())
        base = logit(x.groupby('year').dnf.transform('mean').to_numpy())
        dnf = x.dnf.to_numpy()
        beta = .55
        for _ in range(6):
            prob = expit(base - beta*speed)
            grad = np.dot(speed, dnf - prob) + 200*(beta - .55)
            beta -= grad / (np.dot(speed**2, prob*(1-prob)) + 200)
        # Four approved startup projects by the end of 2009, with large
        # uncertainty about feasibility in the absence of the budget cap.
        return cls(years.n.iloc[-1], d, trend, beta, origin == 2010)

    def field(self, h):
        # Partial extrapolation of the improvement in reliability; crashes
        # and rule changes should keep retirement risk from going to zero.
        rate = clip(self.retirement + clip(.45*self.trend, -.02, -.006)*(h+1), .15, .485)
        # Reversion towards ~10-11 mature teams. Account for the exceptional
        # expansion announcement: Toyota pulling out, and roughly three
        # out of four startups assumed to make it. These are forecasts.
        if self.expansion:
            core = self.last_size - 2
            n = 21.5 + (core + 2*4*.78 - 21.5) * exp(-(h/4.)**1.4)
            startup_mass = (n - core)*exp(-h/6.)
        else:
            n = 21.5 + (min(25., self.last_size) - 21.5) * exp(-h/2.5)
            startup_mass = 0.
        return n, rate, startup_mass


GRID = np.linspace(-3.75, 3.75, 301)
# Most in-season 60-day windows contain about four GPs. Avoid needing
# a future calendar: the number of races affects the skew correction only.
BLOCK = 4


def rank_pmf(probs):
    """Poisson-binomial probabilities of 0,1,...,n-1 opponents ahead."""
    n = probs.shape[-1] + 1
    p = np.zeros((*probs.shape[:-1], n))
    p[..., 0] = 1.
    for i, win in enumerate(np.moveaxis(probs, -1, 0), 1):
        gain = p[..., :i] * win[..., None]
        p[..., :i] -= gain
        p[..., 1:i+1] += gain
    return p


@lru_cache(maxsize=64)
def distribution(n, rate, startup_mass, beta):
    """P(sum of (positionOrder-1) | latent season pace), on GRID.

    Opponents here are a fixed reference distribution, not other queries.
    The spread of season-long pace and race-to-race noise are comparable.
    """
    x = (np.arange(n-1) + .5)/(n-1)
    entrants = startup_mass/n
    if entrants > 0:
        # A lower tail of cars being developed from scratch, rather than
        # uniformly inflating every incumbent's rank when the field grows.
        trim = .4*entrants
        regular_q = (x - entrants)*(1. - trim)/(1. - entrants) + trim
        regular = .70 * ndtri(regular_q.clip(.01, .99))
        startups = -1.60 + .34 * ndtri((x/entrants).clip(.01, .95))
        opponent = np.where(x < entrants, startups, regular)
    else:
        opponent = .70 * ndtri(x)

    # Better cars/drivers tend also to finish more often. Approximate
    # centering adjustment for logit non-linearity.
    intercept = logit(rate) - .5*(1.-2.*rate)*(.70*beta)**2
    retire = expit(intercept - beta*opponent)
    our_retire = expit(intercept - beta*GRID)

    # On a retirement all finishers beat us, as do retirements later
    # than ours. Integrate over our quantile of retirement time.
    quantiles = (np.arange(20) + .5)/20
    exit_pmf = rank_pmf(1. - np.outer(quantiles, retire)).mean(axis=0)

    # Conditional on finishing, integrate over race-day performance via
    # Gauss-Hermite. For an opponent to beat us they must also finish.
    sigma = .65
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    runs = GRID[:, None] + sigma*nodes[None, :]*np.sqrt(2.)
    ahead = ndtr((opponent - runs[:, :, None])/sigma) * (1.-retire)
    finish_pmf = (rank_pmf(ahead)*weights[None, :, None]).sum(axis=1)/np.sqrt(np.pi)
    pmf = finish_pmf*(1.-our_retire[:, None]) + exit_pmf*our_retire[:, None]

    # Convolution conditional on the season, before integrating over car
    # uncertainty. This preserves correlation within a driver's window.
    length = BLOCK*(n-1) + 1
    return np.fft.irfft(np.fft.rfft(pmf, n=length)**BLOCK, n=length)


def forecast(pace, field, beta):
    def normal_pdf(mu, sd):
        return softmax(-.5*((GRID - mu)/sd)**2)

    mixture = (pace.weight * normal_pdf(pace.current, pace.current_sd)
               + (1.-pace.weight) * normal_pdf(pace.career, pace.career_sd))
    size, rate, startup = field

    def point(n):
        pmf = mixture @ distribution(n, rate, startup, beta)
        mean = 1. + np.dot(pmf, np.arange(len(pmf)))/BLOCK
        # Interpolate the 50th percentile within the discrete rank bins.
        cdf = np.cumsum(pmf)
        i = np.searchsorted(cdf, .5)
        median = 1. + (i + .5 - (cdf[i] - .5)/pmf[i])/BLOCK
        # Shrink the median correction; uncertain block size and tails.
        return .6*median + .4*mean

    n = int(size)
    fraction = size - n
    if fraction == 0.:
        return point(n)
    return (1.-fraction)*point(n) + fraction*point(n+1)
