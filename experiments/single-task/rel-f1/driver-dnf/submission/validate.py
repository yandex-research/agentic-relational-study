"""Optional offline validation; not called by run.py. No post-2009 queries."""
import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from run import run, Forecaster
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from exposure import Calendar, combine
from form import training_data
from history import DATA, get_entries
from model import FORM, COMPOSITE, FormModel


LABELS = DATA / 'tasks/driver-dnf/val.parquet'


def supervised_examples(outcomes, year, step=30):
    start = pd.Timestamp(year, 1, 1)
    last = min(start + timedelta(days=1170), pd.Timestamp(2010, 1, 1)-timedelta(days=30))
    blocks = []
    for t in pd.date_range(start, last, freq=f'{step}D'):
        races = outcomes[(outcomes.date > t) & (outcomes.date <= t + timedelta(days=30))]
        if len(races):
            target = 1 - races.groupby('driverId').full.min()
            blocks.append(target.rename('did_not_finish').reset_index().assign(date=t))
    return pd.concat(blocks, ignore_index=True)


def checks(forecaster):
    v = pd.read_parquet(LABELS)
    q = v[['date', 'driverId']]
    with TemporaryDirectory() as d:
        path = Path(d)/'offline.npy'
        run(2005, LABELS, path)
        s = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(s, forecaster.predict(q))
    random_order = q.sample(frac=1, random_state=0)
    np.testing.assert_array_equal(s[random_order.index], forecaster.predict(random_order))
    for i in [0, 77, 188, 373, 550]:
        np.testing.assert_array_equal(s[i:i+1], forecaster.predict(q.iloc[i:i+1]))
    print('Entry point, permutation and singleton tests passed.')


def alternatives(t, origin):
    """Some comparison models using the same feature and exposure code."""
    from catboost import CatBoostRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t = t[t.year < origin]
    status = FormModel(t, origin, FORM, reg=.36, decay=6, interaction=.7,
                       lead_weight=1., rank_weight=0.)
    cols = list(dict.fromkeys(FORM + COMPOSITE + ['year', 'ahead']))
    w = t.races * np.exp2((t.year-origin+1)/7)
    scaler = StandardScaler().fit(t[cols])
    z = scaler.transform(t[cols])
    lr = LogisticRegression(C=.002, max_iter=200, solver='newton-cholesky')
    y = (t.clean/t.races).to_numpy()
    lr.fit(np.vstack((z, z)), np.repeat([1, 0], len(t)),
           sample_weight=np.r_[y*w, (1-y)*w])
    lr_center = np.average(lr.decision_function(z), weights=w)
    trees = []
    for seed in range(4):
        model = CatBoostRegressor(iterations=135, depth=4, learning_rate=.05,
                                  random_seed=seed, verbose=False, thread_count=3,
                                  l2_leaf_reg=4, allow_writing_files=False)
        model.fit(t[cols], t.pace, sample_weight=w)
        trees.append(model)
    pace_center = np.average(t.pace, weights=w)

    def estimate(x):
        p = np.mean([tree.predict(x[cols], thread_count=2) for tree in trees], axis=0)
        return {'status-ridge': 6.3*status.estimate(x),
                'logistic': lr.decision_function(scaler.transform(x[cols]))-lr_center,
                'catboost': 6.3*(p-pace_center)}
    return estimate


def score(m, v, compare=None):
    q = v[['date', 'driverId']]
    x = m.features(q)
    p = m.single_race(x)
    cal = m.calendar.transform(q.date)
    without_moves = m.single_race(m.features(q, mode='lagged'))
    past = Calendar(m.entries, m.origin, with_plan=False).transform(q.date)
    pred = {
        'driver-rate': 1-x.mid_full,
        'lagged-team': 1-combine(without_moves, past),
        'no-calendar': 1-p,
        'lagged-calendar': 1-combine(p, past),
        'final': m.predict(q),
    }
    if compare is not None:
        for name, logits in compare(x).items():
            pred[name] = 1 - combine(m.to_probability(x, logits), cal)
    return {k: roc_auc_score(v.did_not_finish, p) for k, p in pred.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rolling', action='store_true', help='also score Jan 1996-2009 splits')
    parser.add_argument('--dense', action='store_true', help='also use a 6-day stride')
    parser.add_argument('--models', action='store_true', help='also compare alternative models')
    args = parser.parse_args()
    outcomes = get_entries(2010)
    val = pd.read_parquet(LABELS)
    rebuilt = supervised_examples(outcomes, 2005)
    check = rebuilt.merge(val, on=['driverId', 'date'], validate='one_to_one')
    assert len(check) == len(val) == len(rebuilt)
    assert (check.did_not_finish_x == check.did_not_finish_y).all()
    # Cache historical training blocks for the rolling runs. A block depends
    # only on its own winter and its outcome season. Forecaster truncates both
    # entries and training rows to years strictly before each split.
    train = training_data(outcomes, 2010 if args.rolling else 2005)
    auc, dense = {}, {}
    for y in range(1996, 2010) if args.rolling else [2005]:
        m = Forecaster(y, entries=outcomes, train=train)
        v = val if y == 2005 else supervised_examples(outcomes, y)
        compare = alternatives(train, y) if args.models else None
        auc[y] = score(m, v, compare)
        if args.dense:
            dense[y] = score(m, supervised_examples(outcomes, y, step=6), compare)
        if y == 2005:
            checks(m)
    for label, results in [('30-day stride', auc), ('6-day stride', dense)]:
        if results:
            frame = pd.DataFrame(results).T
            frame.loc['mean'] = frame.mean()
            print(label, frame.round(5).to_string(), sep='\n')


if __name__ == '__main__':
    main()
