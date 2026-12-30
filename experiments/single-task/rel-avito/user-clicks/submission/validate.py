"""Optional reproduction: python validate.py 13 (RelBench validation) or 15,17,18."""
import run  # set thread limits first
import argparse
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import roc_auc_score
import pipeline
from events import DATA,DAY,ORIGIN,TEST_DAY


def evaluate(end,v):
    if end==13:
        labels=pd.read_parquet(DATA/'tasks/user-clicks/val.parquet')
    else:
        # The last two cutoffs use shorter, auxiliary follow-up windows.
        stop=min(end+4,TEST_DAY)
        labels=duckdb.sql(f"""
            SELECT s.UserID, count(r.AdID)>1 as num_click
            FROM '{DATA}/db/SearchInfo.parquet' s
            LEFT JOIN '{DATA}/db/SearchStream.parquet' r ON s.SearchID=r.SearchID AND r.IsClick=1
            WHERE s.UserID IS NOT NULL AND date_diff('second',date '{ORIGIN}',s.SearchDate)
              BETWEEN {end*DAY+1} AND {stop*DAY}
            GROUP BY s.UserID
        """).df()
    scores=pipeline.scores(v,shifted=end>=15)
    ids=labels.UserID.to_numpy(dtype=int)
    y=labels.num_click.to_numpy(dtype=int)
    print('cutoff',end,'N',len(ids),'positives',y.sum(),'AUROC',roc_auc_score(y,scores[ids]))
    g=v.loc[ids]
    for k,m in [('warm',g.s>0),('views',(g.s==0)&(g.v>0)),('cold',(g.s==0)&(g.v==0))]:
        q=scores[ids[m]]
        print(k,'N',m.sum(),'true',y[m].mean(),'mean',q.mean(),'auc',roc_auc_score(y[m],q))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('day',type=int,choices=[9,13,15,17,18])
    parser.add_argument('--save',default=None)
    args=parser.parse_args()
    scores=pipeline.fit(args.day,0)
    if args.save:scores.to_parquet(args.save)
    evaluate(args.day,scores)
