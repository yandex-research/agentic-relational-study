# rel-avito / user-clicks

`run.py` trains from the supplied database and writes `predictions/rel-avito/user-clicks.npy` under `/work`. Python 3.12 and the GPU environment in `/input` are assumed; see `requirements.txt`. I use `EVALUATION_SEED=0` (also the default), with deterministic offsets for the individual fits. No saved fitted objects or network access are needed.

## Approach

* Re-create the task at daily midnights. For each training cutoff, aggregate histories through midnight and count context-ad clicks in the following four days, excluding the starting instant and including the ending instant. I verified the labels and IDs against the supplied train and validation tables. For secondary objectives I also use one- and two-day forecasts and examples anchored to the start of an active day, stopping at the database freeze. This lets the final fit use all the history through May 14, including the validation outcomes.
* `events.py` joins impressions, searches, listings, categories and geography, and matches organic slots to later visits. `features.py`, `details.py`, `more.py` and `content.py` summarize volume, recency, session depth, browsing speed, phone and organic response, category mix and concentration, repeats, time-of-week, device, prices, title words and peer activity. `opportunity.py` cross-fits two XGBoost click models by user on the available history. One estimates the opportunity from the page; the other also sees activity within that day. I use the sums of these probabilities and smoothed actual/expected ratios to distinguish propensity from exposure.
* `rankers.py` fits CatBoost, regularized logistic and small neural models on the resulting snapshots. `temporal.py` learns from sequences of daily behavior, using pooling and GRUs, with and without the snapshot features. The ensemble shares supervision between the sparse two-or-more event, any click, and capped click counts. I blend scores in log space. With no searches, I rely more on listing visits, or (with neither searches nor visits) smoothed user-agent, browser-family, OS and device rates.
* The logging distribution changes substantially on May 12: many more users have very short histories and context impressions without observed `IsClick`. The positive rate drops particularly for users with no previous activity. I use the late historical splits to set different approximate prior odds for the three groups. `pipeline.py` uses **past** active examples from the last two observed days to set the corresponding intercepts. Inference scores the UserInfo table before reading the query file; only the final lookup uses query IDs. No device statistic, normalization, calibration, or model is fitted on a query batch.

## Development and selection

I used the supplied validation examples and additional chronological checks. Training labels (including auxiliary labels) stop at the evaluation origin, as do event features and opportunity-model fitting. The following numbers are for development, not estimates from hidden queries. The post-change prior setting was chosen using the late historical checks.

On the May 8 split, sorting by past searches gave 0.6130 AUROC and sorting by past clicks gave 0.6364. With the initial set of history aggregates, log-scaled ridge logistic regression got 0.7041 and a depth-five CatBoost model got 0.7030. Averaging the log predictions from these model types trained on both any click and multiple clicks gave 0.7073. Extra exposure, session and text features had small, mixed effects separately. Multi-horizon daily models and active-day sampling were useful complements on users with prior searches. For users with neither searches nor visits I preferred the pooled device/agent estimates to a high-capacity model (0.5695 versus 0.5548 for the initial blend within that group). I raised the active-day component from 29% to 43% of the warm-user blend: the change was small but consistently favorable on May 8, 10 and 12. I used fixed weights rather than fitting a stacker to a few hundred validation positives.

Run `python validate.py DAY` from the submission directory to reproduce a temporal check. GPU and parallel reductions may produce small numerical variations.

| DAY | Forecast origin | Follow-up | Rows | Ensemble AUROC |
|---:|:---|---:|---:|---:|
| 13 | May 8 (supplied validation) | 4 days | 21,183 | 0.7184 |
| 15 | May 10 | 4 days | 40,308 | 0.7217 |
| 17 | May 12 | 2 days | 34,561 | 0.7091 |
| 18 | May 13 | 1 day | 18,476 | 0.6951 |

The last two rows are short-horizon diagnostics only, not four-day results. They stop at May 14. The windows overlap, so the scores are not independent. I tested a full-history run with a small synthetic ID list, including repeats, to check output type, order and runtime (about 13 minutes). I evaluated the final blend weights using the saved per-model validation outputs. The masked evaluation queries are not needed for development.
