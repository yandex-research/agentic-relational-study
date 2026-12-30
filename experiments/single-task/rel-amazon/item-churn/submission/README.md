# rel-amazon / item-churn

Run `python /input/submission/run.py` offline in the supplied environment. The default base seed is 0 (`EVALUATION_SEED`); the member seeds and hyperparameters are in `trainer.py`. Uses Python 3.12.12, the packages in `requirements.txt`, CUDA and the system C++ compiler (the small OpenMP aggregation kernel is built locally). No downloaded assets or saved fitted models. As usual, parallel GPU training may introduce small numerical variations.

## Prediction and time splits

I used the SQL definition, not the wording in the task docstring: the positive label is **no** review in `(t, t+91 days]`. The retrospective eligibility window is `(t-91 days, t]`. Feature snapshots contain only reviews through `t`, including the cutoff day. There are two types of label sources: the supplied task tables and additional examples computed using these same windows. At evaluation the last labeled snapshot is 2015-10-01, with its outcome through 2015-12-31. Training schedules use the 91-day task grid and offsets of approximately a month, with some additional 15-day offsets in the most recent year. All labels, including auxiliary count bands and shorter horizons, must be complete by the forecast date.

I validated with a rolling split at 2015-01-01 (to match the test season), and with the supplied 2015-10-01 validation split. At each split I trained only through the last fully observed window, with all aggregates and learning confined to the frozen data. `python /input/submission/run.py --validation` runs the October split instead of making a submission. It reports AUROC after scoring. The test path scores the entire catalogue from the database, then reads only the masked product IDs to index the finished probability vector. Nothing is fitted on, or aggregated over, the test queries.

## Features and models

* `build.py` orchestrates independent snapshots. `features.py`, `intensity.py`, `horizon.py`, `bayes.py` model recency, interarrival gaps, distinct activity, verified demand and time since launch. Exposure is not constant: the volume of reviewing on Amazon changed considerably. I estimated review opportunity from aggregate daily activity on established books. I used decayed counts divided by integrated exposure under several post-release decay curves, and also combined curves using how well they explain the positions of earlier reviews.
* `catalogue.py`, `season.py`, `details.py`, `text.py` include price, edition, author/series, product-key neighborhoods, seasonal effects for genres and title words, review style, and indicators of advance reviews, promotions, school and gift purchases. `context.py`, `cohort.py` and `graph.cpp` characterize the audience using customer histories, customer-key distributions, overlapping readership, other titles by the same author and recent trends of co-reviewed books. These are functions of database keys and time-stamped events, not the storage order of queries.
* `columns.json` freezes several feature subsets chosen using feature importance in development training fits. `trees.py` trains CatBoost and XGBoost with recency weighting. I used both binary labels and softened labels that decrease with the count of future reviews. The latter approximate `a**count`; if arrivals are Poisson then the expectation raised to `1/(1-a)` is the zero-arrival probability.
* `neural.py` trains small MLPs and shared-weight multi-head ensembles with auxiliary count and subwindow targets. Some also encode the last 24 reviews or a monthly activity panel using learned per-event transformations and attention pooling (`events.py`, `panel.py`). Scaling uses only training rows. Several fits account for variation in the overall churn rate by partially removing date-specific intercepts **in the training loss only**. Inference uses fixed model parameters and running statistics. I combine the two model families in log-odds space.

## Development results

AUROC in development (LightGBM 4.7.0 was used only for exploration):

| Experiment | Jan 2015 | Oct 2015 |
|---|---:|---:|
| LightGBM, review counts, age, recency and time | 0.8087 | 0.8207 |
| LightGBM, richer timing, ratings and catalogue metadata | 0.8175 | 0.8257 |
| CatBoost, also reviewer and catalogue context, text and market cohorts | 0.8243 | 0.8311 |
| CatBoost with exposure, season and co-read graph features, quarterly | 0.8251 | 0.8327 |
| CatBoost with extra monthly snapshots and time weights | 0.8260 | 0.8335 |
| Multi-head neural net with review events and extra monthly snapshots | 0.8270 | 0.8355 |
| Final tree ensemble alone | 0.82736 | 0.83491 |
| Final neural ensemble alone | 0.82705 | 0.83533 |
| **Final blend** | **0.82766** | **0.83561** |

I retained the exposure and co-read features for improvements on both dates. In experiments with count supervision, softening the tree targets was useful; an explicit negative-binomial neural likelihood was less reliable. The boosted trees were relatively strong on January, and the networks on October. Blending reduced errors on both splits, with a fairly flat optimum; I chose 46% tree / 54% neural score. I kept some monthly and some quarterly fits for diversity; going as far as twice-monthly snapshots only helped some variants. The final recipe uses 4 CatBoost, 3 XGBoost and 10 neural fits, with seed offsets, training calendars and weights listed in `trainer.py`.

The October run used 37 training dates (6,122,523 rows including overlapping windows). I checked the feature build from the raw parquet files, then ran the submission entry point in validation mode with those snapshots cached. I also checked the NumPy output shape, finiteness and indexing on validation IDs. The evaluator needs no cached files: preprocessing writes temporary features under `/work/churn_evaluation` and predictions to `/work/predictions/rel-amazon/item-churn.npy`.
