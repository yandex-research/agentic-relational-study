# User engagement on rel-stack

**Run:** `python /input/submission/run.py` (or `python submission/run.py` during development). The default path uses `EVALUATION_SEED=0`, reads the evaluator's masked parquet, and writes a 1-D array of probabilities in input order to `/work/predictions/rel-stack/user-engagement.npy`. The environment is Python 3.12 with the versions in `requirements.txt` and one CUDA GPU. No downloads or precomputed features are needed.

**Backtest:** `python /input/submission/run.py --validate 2020-10-01`. This mode uses only supplied task tables, reports AUROC and log loss, and does not read the test file. Another supplied training date can be substituted for an earlier temporal split.

## Method

- The actual task SQL uses **91 days**, with the left endpoint excluded. I use the supplied examples from 2011 on, admitting a row to training only if its full window has ended. The final fit includes the October validation examples. All database tables are filtered to the start of the split. Prefix lookups at each example's own timestamp give histories, gaps and recent activity. I use initial post markdown from postHistory for the text features.
- Important distinctions are between one extended discussion and visits to new threads, between author-initiated activity and feedback from others, and between joining the site to make a post and already having a network account. In particular I compare signup to first activity, and the network-wide AccountId to a rolling upper frontier of newly created accounts. I include implicit actions (accepting an answer inferred from votes, editing, earning particular badges), feedback rates and response delays. There are also profile and text-style features.
- The auxiliary text predictors are sparse ridge regressions of persistence and participation on post, tag, comment or profile text. They use **author-disjoint cross-fitting**. Only follow-up windows fully observed in the frozen training database supervise these regressions. Text statistics are learned from database records, not prediction rows.
- The model is a log-odds blend of MLPs (70%), XGBoost (16%) and LightGBM (14%). I use both broad and hand-pruned feature sets. The MLPs use signed log transforms and training-only normalization. Most fits share hidden layers with auxiliary engagement heads at different horizons and for different types of activities; censored targets are masked. Only the main 91-day head is used at inference. Configurations, seed offsets and checkpoint ranges are in `models.py`; the feature sets are in `columns.py`. There is no query-batch rank normalization or fitting.
- I kept a small log-odds correction for initial site choice and profile maintenance (HTTPS website and AboutMe versus Autobiographer). Its scale is deliberately small: temporal comparisons suggested some underprediction in those groups after extended inactivity, but overall improvements were only around 0.0001 AUROC. The badge heuristic distinguishes signups before/after the sharp fall in same-day Autobiographer awards in April 2020.

## Selection

The submitted ensemble scored **0.91279 AUROC** on the official 2020-10-01 validation split (85,825 users, 2,406 positives). It scored 0.90564 and 0.91387 when separately backtested at 2020-01-02 and 2020-07-02. These are development results, not estimates obtained from test queries.

I compared models at 2019-01-03, 2019-07-04, 2020-01-02, 2020-04-02, 2020-07-02 and 2020-10-01, rebuilding the dated database at each split. The following are development AUROCs (unweighted mean over the six dates, and on the official validation date):

| Experiment | Mean | Validation |
|---|---:|---:|
| Time since last contribution only | 0.8587 | 0.8680 |
| CatBoost + MLP, activity, profile, badges and feedback | 0.9043 | 0.9104 |
| Same with style and post text predictors | 0.9052 | 0.9116 |
| Multi-task MLP, selected 250-feature set | 0.9062 | 0.9124 |

On the official split, an ablation of the 250-feature MLP went from 0.8989 with contribution histories alone to 0.9064 with implicit activity, feedback and badges, 0.9111 after including account and lifecycle features, and 0.9124 with text. Training on two extra dates per quarter, recurrent day-history encoders, and holding out each scored user's history of training labels did not consistently improve the blend. Shallow boosted trees were individually weaker but helped when blended, so I gave them a minority weight.
