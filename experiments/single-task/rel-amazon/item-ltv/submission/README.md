# rel-amazon/item-ltv

Run `EVALUATION_SEED=0 python /input/submission/run.py` in a fresh `/work` in the supplied environment. The output is `/work/predictions/rel-amazon/item-ltv.npy`. Dependencies are in `requirements.txt`; the C++ helpers are compiled locally. No downloads or pretrained files are needed. Intermediates go to `/work/cache` (override with `AMAZON_WORK`). Use an empty cache to reproduce from scratch.

## Validation and selection

Use `EVALUATION_SEED=0 python submission/run.py --validate` from `/work` during development. Add `--quarters-back 3`, `2`, or `1` for the January, April, or July 2015 origin. `--fast` is a reduced smoke test only. `prepare.py` specifies dates and `forecast.py` specifies model parameters and seed offsets.

| Model | 2015-10-01 validation MAE |
| --- | ---: |
| Price alone | 56.25 |
| Rounded last-four-quarter review rate (weights .60/.18/.08/.14, minimum one) times price | 54.00 |
| CatBoost on log count (600 trees) | 31.90 |
| CatBoost on residual from a history-based forecast | 31.62 |
| Initial tabular neural net with count likelihood | 31.29 |
| Neural ensemble before final calibration | 30.36 |
| **Final system** | **29.64** |

The full system also scored **34.52 MAE** at 2015-01-01. These are development results; the test queries were not available. I used temporal splits for selection, freezing the history and training labels at each origin.

* For items with history that were under 240 days old or had at least four reviews in the last 91 days, I compared quarterly tabular training to denser training including review trajectories. The latter reduced MAE **on that subset** in Jan/Apr/Jul/Oct from 67.24/61.44/61.77/56.30 to 66.48/58.84/59.10/56.10. I retained both, emphasizing trajectories on younger items. A negative-binomial mixture and a separate attention network over authors’ books were not consistently better.
* Adding text-based launch priors to the cold-start models helped on all four folds, e.g. reducing **new-item** MAE from 106.41 to 104.46 in January and 102.45 to 101.75 in October.

## Method

The response is price times review count. I model the conditional **median count** and apply the exact price. I verified the label construction against the validation table. Quarterly and overlapping snapshots use the task's product grouping, history through the origin, and labels over the next 91 days. Training windows end by the forecast cutoff, including the RelBench validation period for the final refit.

* For ongoing items I forecast a correction to a recent rate, using spikes, gaps, launch timing, seasonality, smoothed rates, verified/rating/text statistics, and the behavior of past reviewers on other books. A market activity index normalizes changes in review traffic. I estimate future activity from trailing volumes, damped seasonality and a partial rebound after a holiday slump. The abrupt traffic change late in 2015 makes the extent of this rebound uncertain.
* For new and pre-release books I use author backlists, prior launches, series, catalog neighborhoods as imprint proxies, editorial coverage, cross-mentions, and TF-IDF ridge models trained on earlier books. A rule for month-start promotions uses early reviews and performance of comparable historical launches.
* The supervised PyTorch ensemble uses discretized logistic likelihoods and smoothed absolute loss on log count. For new titles I also estimate exceedance probabilities and invert the CDF at 0.5. The trajectory models process progressively wider history bins, with and without time convolutions. I blend in log space by age and activity. The entire catalog is forecast **before** reading the query file; only final indexing uses that file.
