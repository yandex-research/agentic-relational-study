# rel-avito / user-visits

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. It uses Python 3.12.12, g++ 11.4.0 with OpenMP (for `features.cpp`) and the packages in `requirements.txt`. No installation, model downloads, precomputed features or saved weights are needed. `forecast.py` has the model recipes and weights. Model `i` (zero-based) uses initializations `EVALUATION_SEED + 100*i + j` for `j` from zero to the recipe's seed count minus one.

## Method

* The task SQL groups visits in `(t,t+4d]`. The negative class includes repeated visits to just one ad, not just one-event sessions. I generated daily rolling examples by the same range join. Reconstructing the supplied dates gave exact matches for all 86,619 training and 29,979 validation rows and labels. Features always use events at or before the snapshot. `run.py` scores the entire UserInfo table before reading the query file for lookup.
* `events.py` merges the visits, phones and searches, including ad, location, category and search-result attributes. I focused on how deeply people browse **when they visit**: distinct and effective ad counts, revisits, days and sessions with just one ad, searches without views, pacing, phone requests and freshness. I used several time scales and accounted for Russia's May holidays. `profiles.py` calls the C++ aggregations; `context.py` adds calendar and user-group estimates.
* `panel.py` makes 1-, 2- and 4-day labels and auxiliary count and engagement targets. A label receives weight only if its window is fully observed. In the history on May 12–13, context ads start having missing click flags and activity often stops at such a search. To approximate this change in logging, I also train on older trajectories hypothetically stopped at a random search. I integrate over candidate stopping points with soft counts, varying the length of the follow-up search period. These are only training outcomes, not features. The full search period must be historical too.
* Returning-user models combine a profile MLP with either no sequence, pooled session vectors or a GRU over the last 16 or 32 sessions. They share information between horizons and average logits over outcomes, late epochs and seeds. With no visits I instead use partially pooled browser/platform effects from historical labels and the browsing intensity of other users of that browser. I chose small calibration adjustments on temporal splits. For example, among users with no prior views or searches the positive rate fell from 85.6% on May 8 to 81.7% on May 10 (both four-day horizons), motivating a lower cold-start intercept in the late regime. Nothing is tuned to the query batch.

## Selection (AUROC)

| Frozen at midnight | Horizon | Examples | Prior distinct ad count | CatBoost | Selected ensemble |
|---|---:|---:|---:|---:|---:|
| May 8, RelBench val | 4 days | 29,979 | .6882 | .7198 | .7287 |
| May 10 | 4 days | 40,509 | .6888 | .7116 | .7161 |
| May 12 | 2 days | 32,691 | .6615 | .6889 | .6977 |

I tried CatBoost (reference: depth 5, 250 rounds on rolling snapshots), LightGBM, profile nets, daily and session sequence nets, and different forms of pooling for cold users. The multi-task networks generally ranked returning users best. I favored session models and calendar features for their robustness in the later windows, and retained profile-only models for diversity. The last row is a shorter-window diagnostic of the changed logging regime, **not** another estimate for the four-day task. These are development results; the splits overlap and were used in model selection. No test score was used.

I also ran the full May 14 fit and checked the prediction-file interface using a fixture of validation IDs, including reordering and duplicates. This took about 5.4 minutes on the provided machine.

Reproduce the ensemble checks with `python run.py --validate 13`, `python run.py --validate 15`, or `python run.py --validate 17 --horizon 2` from this directory. Day zero is April 25. For the actual submission the history is refrozen at May 14, with all eligible training labels regenerated then, including the validation window.
