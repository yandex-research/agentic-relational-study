"""Optional time-split evaluation. No test queries are read."""
import run  # set thread limits first
import pandas as pd
from sklearn.metrics import roc_auc_score

from history import DB, VAL, TEST, WEEK, History
from model import scores


def main():
    official = pd.read_parquet(DB.parent / 'tasks/user-ignore/val.parquet')
    saved_training_rows = {}
    result = {}
    # Disjoint Thursday windows, followed by RelBench validation (which
    # overlaps the last such window and is reported separately).
    for t in [*pd.date_range('2012-10-04', TEST - WEEK, freq=WEEK), VAL]:
        db = History(t)
        pred = scores(db, t, cache=saved_training_rows, detail=True)
        if t == VAL:
            y = official.set_index('user').target
        else:
            y = (History(t + WEEK).examples(t) >= 3).astype(int)
        metric = {k: roc_auc_score(y, pred.loc[y.index, k]) for k in pred}
        result[str(t.date())] = metric
        print(t.date(), 'n =', len(y), 'AUROC =', round(metric['final'], 6), flush=True)
    results = pd.DataFrame.from_dict(result, orient='index')
    results.loc['Thursdays'] = results.iloc[:-1].mean(axis=0)
    results.loc['Nov Thursdays'] = results.iloc[4:8].mean(axis=0)
    print(results.round(6).to_string())


if __name__ == '__main__':
    main()
