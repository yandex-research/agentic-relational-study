"""Translate the frozen driver/constructor state to uncertain future pace."""

from dataclasses import dataclass
from math import exp, isnan

import numpy as np


def clip(x, lo, hi):
    return min(hi, max(x, lo))


@dataclass(frozen=True)
class Pace:
    # Mixture of two normals on the single-season latent pace scale.
    current: float
    current_sd: float
    career: float
    career_sd: float
    weight: float


def junior_pace(merit, row, age, h):
    """For a new driver not yet placed. Estimate development from the distance
    to F1, age and how much time there is to progress through the ranks.
    """
    level = np.interp(merit, [1, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6],
                      [-1.68, -1.25, -.66, -.28, -.04, .24, .64, .92, 1.15])
    years = clip(age - 20., 0, h)
    barrier = (.44 + .115*clip(merit - 3.25, 0, 1.75)) * exp(-.4*years)
    lag = max(0., 1. - h/2.75)
    delay = (.12 + .13*(not row.ready) + .17*clip(merit - 3.5, -1, 1.25)) * lag
    level -= barrier + 1.5*delay
    level += .04 if row.ready else -.09
    level += .04*min(years, 5) - .052*clip(row.age - 22, -2, 5)
    level += .09*clip((22. - row.age)/2, -1, 1) * (1.-lag)
    level -= .12*clip(21. - age, 0, 1.5) + .09*isnan(row.merit)
    return level


def project(row, h, age, expansion):
    """h is years beyond the first season, not the driver's race count.

    Faster = larger z. Piecewise linear functions are priors in units
    of the normal scores in history.py, not predicted finishing positions.
    """
    u = row.merit if not isnan(row.merit) else 2.5 + .125*clip(22-row.age, 0, 7)
    placed = not isnan(row.budget)
    budget = row.budget if placed else row.link
    linked = not isnan(budget)
    new = row.n == 0
    junior = new and not placed
    elite = np.interp(u, [1, 5, 5.5, 6], [0, 0, .7, 1])
    # Use the surprise vs the rating expected given pedigree, not a second
    # copy of the same signal. Also account for recent form within the team.
    edge = clip(row.rating - .044*(u - 2.85), -.08, .08) * min(row.n / 36, 1.)
    decline = (.027*max(0, age-31) + .027*max(0, age-35) + .032*max(0, age-39))
    novice = .15 * exp(-row.n/12 - .9*h)
    rust = .052 * min(row.gap, 4) * exp(-h)
    growth = 1. - exp(-h/1.5)

    # On a long horizon the car is unknown. A driver's pedigree affects
    # not just racecraft but also what equipment they are likely to secure.
    if junior:
        career = junior_pace(u, row, age, h)
    else:
        career = np.interp(u, [1, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6],
                           [-1.45, -1.09, -.56, -.27, -.01, .19, .47, .86, 1.19])
        upside = .055*clip(25-row.age, 0, 5) + .035*clip(23.5-row.debut, -2.5, 4.)
        # Good young established drivers can move up the grid.
        market = clip((u-3.5)*2, 0, 1) * (1. - elite)
        upside += .1*clip((27-row.age)/3., -.75, 1.) * market
        career += upside*growth + 1.5*edge + .11*elite + .2*row.relative
        career -= decline + .018*max(0, age-31) + .8*novice
    if row.n < 40:
        career += row.backing*(.16 + .135*growth)
    # Expansion makes more low-resource seats available, especially to
    # less sought-after drivers. Don't extend the shock indefinitely.
    career -= expansion*.18*clip(3.5-u, 0, 1)
    career = clip(career, -2.25, 1.46)
    career_sd = .61 + .12*new - .094*min(abs(u-4), 1.7)

    if not linked:
        return Pace(career, career_sd, career, career_sd, 0.)

    # More certain near-term seat. Combine resources with pace measured
    # at several horizons. A driver moving teams takes their skill but not
    # their old car with them. A startup cannot rely on a predecessor's car.
    car = np.interp(budget, [0, .4, 1, 1.8, 2.4, 3., 3.5, 3.8, 4.],
                    [-1.60, -1.15, -.73, -.34, -.10, .10, .34, .68, .92])
    if not isnan(row.car_form):
        car += .13 * (row.car_form - car)
    if row.startup:
        car -= .38
    pace = car + .215*(u - 4.25) + 1.35*edge + .19*elite
    pace -= .83*decline + novice + rust
    if row.same_team:
        pace += .55*row.relative*exp(-h/4)
    pace_sd = .42 + .10*(1. - exp(-.8*h)) + .11*(not placed)
    # The extremes (title organizations and low-budget teams) often
    # remain distinct for a while, even as the midfield reshuffles.
    memory = 2.25 * (1 + .5*(budget > 3.7) + .62*(budget < .9) + .45*row.startup)
    weight = exp(-h/memory) * (1. if placed else .57)
    return Pace(clip(pace, -2.45, 1.54), pace_sd, career, career_sd, weight)
