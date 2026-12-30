"""Optional conventional ML comparison on the RelBench validation table."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from data import drivers, official_val, records
from paddock import OUTLOOK


METRICS = ['qscore', 'rscore', 'qz', 't6', 'top', 'pole', 'pod', 'win']


def teammate_skill(h, year):
    # Penalized least squares for skill differences between teammates.
    a = h[['d', 'raceId', 'team', 'q', 'qz', 'position', 'year', 'age', 'frac']].copy()
    a['pid'], names = pd.factorize(a.d)
    a['adj'] = (-.28 * np.exp(-a.groupby('d').cumcount() / 18.)
                - .025 * (a.age - 32).clip(lower=0) - .04 * (22 - a.age).clip(lower=0))
    b = a.merge(a, on=['raceId', 'team', 'year', 'frac'], suffixes=('', '2')).query('pid < pid2')
    w = np.exp((b.year + b.frac - year) * .25).to_numpy()
    finish = np.sign(b.position2 - b.position).fillna(0)
    y = (.4 * (2 * (b.q < b.q2) - 1) + .5 * (b.qz - b.qz2).clip(-1.25, 1.25)
         + .1 * finish - b.adj + b.adj2)
    eye = np.eye(len(names))
    x = eye[b.pid] - eye[b.pid2]
    return pd.Series(np.linalg.solve((x.T * w) @ x + 5 * eye, (x.T * w) @ y), index=names)


def aggregates(h, key):
    frames = []
    for i, part in enumerate(h):
        g = part.groupby(key)
        stats = g[METRICS].mean()
        stats['median'] = g.qz.median()
        stats['n'] = g.size()
        stats['best'] = g.qscore.max()
        if key == 'team':
            stats['leader'] = part.groupby(['team', 'raceId']).qscore.max().groupby('team').mean()
        frames.append(stats.add_prefix(f'{key}_{i}_'))
    seasons = h[0].groupby(['year', key])
    best = seasons[METRICS].mean().loc[seasons.size() >= 6].groupby(key).max()
    frames.append(best.add_prefix(f'{key}_peak_'))
    return pd.concat(frames, axis=1).fillna(0.)


def features(data, year, cases):
    x = data[(data.year >= year - 14) & (data.year < year)].copy()
    last = x[x.year == year - 1]
    parts = [x, x[x.year >= year - 4], x[x.year >= year - 2], last, last[last.frac > .55]]
    d, t = aggregates(parts, 'd'), aggregates(parts, 'team')
    d['last_team'] = x.groupby('d').team.last()
    d['gap'] = year - 1 - x.groupby('d').year.max()
    d['debut'] = x.groupby('d').age.min()
    d['skill'] = teammate_skill(x, year)
    d['young_skill'] = d.skill * ((29 - d.debut) / 6).clip(0, 1.5)
    t['adjusted'] = (x.qz - x.d.map(d.skill)).groupby(x.team).mean()
    t['recent_adjusted'] = (last.qz - last.d.map(d.skill)).groupby(last.team).mean()
    rows = cases[['d']].join(d, on='d')
    if 'team' in cases:
        # Learn the conditional performance of each historical driver-car pair.
        rows['team'] = cases.team
    else:
        # No future cars at inference; last known seat plus announced transfers.
        moves = {k: v for k, v in OUTLOOK[year].moves.items() if v != 'open'}
        rows['team'] = rows.d.map(moves).fillna(rows.last_team)
    rows = rows.join(t, on='team')
    birth = drivers().set_index('driverRef').dob
    rows['age'] = (pd.Timestamp(year, 7, 2) - rows.d.map(birth)).dt.days / 365.25
    rows['old'] = (rows.age - 30).clip(0, 12)
    rows['young'] = (27 - rows.age).clip(0, 9)
    rows['stay'] = rows.last_team.eq(rows.team).astype(float)
    rows['new'] = rows.d_0_n.isna().astype(float)
    rows['new_team'] = rows.team_3_n.isna().astype(float)
    rows['gap'] = rows.gap.fillna(2)
    rows['debut'] = rows.debut.fillna(rows.age)
    return rows.drop(columns=['d', 'team', 'last_team']).fillna(0.)


if __name__ == '__main__':
    cutoff = 2005
    h = records(cutoff)
    h['qscore'] = np.exp(-(h.q - 1) / 5)
    h['rscore'] = np.exp(-(h.position - 1) / 4).fillna(0)
    h['t6'] = h.q.le(6)
    h['pole'] = h.q.eq(1)
    h['pod'] = h.position.le(3)
    h['win'] = h.position.eq(1)
    pairs = (h[h.year >= 1976].groupby(['year', 'd', 'team'], as_index=False)
             .agg(n=('q', 'size'), y=('top', 'sum')))
    x = pd.concat(features(h, year, cases) for year, cases in pairs.groupby('year'))
    norm = StandardScaler().fit(x)
    val = official_val()
    val['d'] = val.driverId.map(drivers().driverRef)
    xv = norm.transform(features(h, cutoff, val))
    w = np.stack([pairs.n - pairs.y, pairs.y], axis=1).reshape(-1)
    y = np.tile([0, 1], len(pairs))[w > 0]
    xt = np.repeat(norm.transform(x), 2, axis=0)[w > 0]
    for m in [LogisticRegression(C=.002, max_iter=400, solver='newton-cholesky'),
              CatBoostClassifier(iterations=160, depth=4, learning_rate=.045, l2_leaf_reg=6,
                                 random_seed=0, thread_count=4, verbose=False,
                                 allow_writing_files=False)]:
        m.fit(xt, y, sample_weight=w[w > 0])
        print(type(m).__name__, roc_auc_score(val.qualifying, m.predict_proba(xv)[:, 1]))
