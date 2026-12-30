"""Map a driver and a horizon to pre-season features."""
import numpy as np
import pandas as pd

from history import age_penalty, winter
from paddock import backing, seat_hint
from pedigree import pedigree


def history_features(rows, entries, origin, mode='forecast', state=None):
    """Rows contain driver, dob, year. 'year' is the year being predicted.

    'fit' is ONLY used for historical labels before the validation/test
    boundary. In fitting, the first-round team proxies a winter contract;
    in forecasting, use only lags and winter information at the cutoff.
    """
    d, t = winter(entries, origin) if state is None else state
    x = rows.reset_index(drop=True).join(d, on='driver')
    x['origin'] = origin
    x['ahead'] = x.year - origin
    x['age'] = x.year + .5 - (x.dob.dt.year + x.dob.dt.dayofyear/365.25)
    if mode == 'fit':
        start = entries[(entries.year == origin) & (entries['round'] == 1)]
        lookup = start.drop_duplicates('driver').set_index('driver').team
        x['car'] = x.driver.map(lookup).fillna('unknown')
    else:
        default = x['last'].where((x.gap == 0) & x['last'].isin(t.index), 'unknown')
        if mode == 'forecast':
            x['car'] = [seat_hint(n, origin, s) for n, s in zip(x.driver, default)]
        else:
            x['car'] = default  # no transfer information, for ablation
    x = x.join(t, on='car')
    x['unknown'] = (x.car == 'unknown').astype(float)
    x['new'] = (x.team_speed.isna() & (x.unknown == 0)).astype(float)
    x['n'] = x.n.fillna(0)
    x['gap'] = x.gap.fillna(0).clip(upper=4)
    x['exp'] = x.n / (x.n + 20)
    x['old'] = np.clip((x.age-31)/10, 0, 1.3)
    x['young'] = np.clip((28-x.age)/8, 0, 1.3)
    x['early'] = .35*(x.debut < 23) + .65*((26-x.debut)/5.5).clip(0, 1.15).fillna(0)
    x['badge'] = x.badge.fillna(0)
    x['rating'] = x.rating.fillna(0)
    x['drating'] = x.rating - age_penalty(x.age, x.n+12+17*x.ahead)
    x['rook'] = np.exp(-(x.n + x.ahead*10)/15)
    x['ped'] = x.driver.map(lambda s: pedigree(s, origin))
    x['jr'] = x.ped * 12/(12+x.n)
    x['junior'] = x.ped * 9/(9+x.n)

    # Shrink very short histories toward rookie defaults, especially for
    # noisy statistics such as crashes and individual teammate differences.
    w = x.n/(x.n+5)
    x['mid_full'] = w*x.mid_full.fillna(.17) + (1-w)*.17
    for k in ['last_speed', 'late_speed', 'long_speed', 'mid_speed']:
        x[k] = w*x[k].fillna(x.mid_speed).fillna(.345) + (1-w)*.345
    w = w*x.n/(x.n+10)
    for key, base in [('long_vs_acc', -.04), ('long_vs_class', -.07),
                      ('long_vs_full', -.16), ('long_diff_speed', 0), ('long_diff_place', 0)]:
        x[key] = w*x[key].fillna(base) + (1-w)*base
    x['safety'] = x.long_vs_acc + .30*x.long_vs_class
    x['dpace'] = .42*x.mid_speed + .40*x.long_speed + .18*x.last_speed

    # No constructor hint: use an ability-dependent, regressed prior. Drivers
    # with no history at all typically start in the lower part of the field.
    default = (.27 + .65*(x.dpace-.345) + .12*x.exp + .45*x.drating
               - .025*x.gap).clip(.16, .71)
    x['backing'] = np.where(x.unknown, default, x.car.map(lambda s: backing(s, origin)))
    x['strong'] = (x.backing > .60).astype(float)
    x['elite'] = .60*(x.backing > .70) + .40*(x.backing > .65)
    x['low'] = (x.backing < .26).astype(float)
    x['team_driver'] = x.team_driver.fillna(0)
    x['tpace'] = (.45*x.team_speed.fillna(x.backing) + .22*x.tlate_speed.fillna(x.backing)
                  + .33*x.tlong_speed.fillna(x.backing))
    return composites(x)


def composites(x):
    # Second view for the model. Separate a constructor projection (blending
    # resources with observed form) from a portable driver skill estimate.
    u = (.29 + .13*x.exp + .48*(x.dpace-.35) + .48*x.rating + .10*x.badge
         + .035*x.junior - .017*x.gap)
    x['potential'] = np.where(x.unknown, u.clip(.19, .68), .56*x.backing + .44*x.tpace)
    x['agepen'] = np.minimum(.18, .0013*np.maximum(x.age-32, 0)**2)
    x['gap_def'] = x.gap*(.02 + .025*x.old)
    form = .60*x.last_speed + .4*x.late_speed
    prime = np.clip((28-x.age)/7, -.6, 1.1)
    x['driver_strength'] = (
        .44 + .81*x.rating + .32*x.long_diff_speed + .19*x.long_diff_place + .2*(x.dpace-.45)
        + .08*(form-x.long_speed) + .07*x.badge + .04*x.early + .055*prime + .07*x.junior
        - .10*x.rook - x.agepen - x.gap_def)
    return x


def training_data(entries, cutoff, first=1986):
    """Additional labeled examples: forecast up to four seasons from each
    winter. All labels, including auxiliary pace labels, are before cutoff.
    """
    history = entries[entries.year < cutoff]
    s = history.groupby(['year', 'driver', 'dob'], as_index=False).agg(
        races=('full', 'size'), clean=('full', 'sum'), pace=('speed', 'mean'))
    # Pace rank with a little shrinkage for short part-season drives.
    speed = (s.pace-.30)*s.races/(s.races+2)
    s['strength_rank'] = speed.groupby(s.year).rank(pct=True)
    blocks = []
    for year in range(first, cutoff):
        rows = s[(s.year >= year) & (s.year < year+4)]
        blocks.append(history_features(rows, history, year, mode='fit'))
    return pd.concat(blocks, ignore_index=True)
