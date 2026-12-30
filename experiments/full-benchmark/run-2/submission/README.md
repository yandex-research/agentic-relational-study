# Local forecasting system for the 21 RelBench v1 entity tasks

## Running

- Evaluation: `python /input/submission/run.py` in a fresh `/work` using the provided environment. The outputs are `/work/predictions/rel-<dataset>/<task>.npy`.
- Reproduce the development split without test files: `python /work/submission/run.py --valid` (or use `/input/submission/run.py` if mounted there). This writes `/work/validation` and prints MAE for numeric tasks and ROC-AUC for binary tasks. Positional dataset names without `rel-` optionally restrict a run, e.g. `--valid event avito`.
- The driver runs datasets sequentially, with one Python worker at a time to release CPU/GPU memory between datasets. See `requirements.txt` for direct Python requirements in the supplied environment (Python 3.12). The two shopping datasets also use the environment's `g++` 13.3.0 with OpenMP. Intermediate shopping matrices are rebuilt under `/work`, not loaded from a development cache. Budget about 40 GB of scratch space.
- All parameters are in the source files. Base seed 0, with fixed distinct ensemble/sampling seeds. Small floating-point variation is possible, particularly with GPU boosting. No network access is needed. The inductive TabPFN model is the supplied `/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors`. `pubmed/` contains a frozen, general-purpose sentence encoder from NeuML (attribution and changes in `pubmed/NOTICE`, Apache License in `pubmed/LICENSE`); `embed.py` implements its inference locally. No task-fitted weights are shipped.

## Protocol

`core.py` defines validation and test cutoffs and filters dated tables using the parquet metadata. The large review text table is filtered in chunks in `amazon.py`. I used the supplied validation tables with one frozen database per dataset, including for multi-year F1. For evaluation the cutoff moves forward, supervised history includes the known validation labels, and engineered windows are regenerated. No parameters or feature statistics are fit to the query tables. Aggregated features come from the historical database. TabPFN inputs at inference are fixed database populations, not batches selected from the query files. Models that use query-row feature lookups do so independently. The final arrays follow the input order.

## Design and selection

I optimized for ranking on the binary tasks and conditional medians on the monetary/count/rate tasks. I selected models and simple blends by temporal validation and domain plausibility, preferring moderate blends when estimates were noisy.

- **F1.** Open-loop forecasts far beyond the last observed race. I used an expert prior on pace based on pre-season information (teams, driver records, transfers, junior series and career stage). It decays toward a longer-horizon skill prior. The DNF rule includes lapped finishes; the model adjusts its exposure to multiple races using the pre-cutoff calendar. No updates from racing during validation or test.
- **Event.** Alternative training weeks, invitation/response rates at several time scales, demographics, friend and co-invitee activity. CatBoost with regularized logistic and TabPFN estimates. Attendance predicts the median via exceedance probabilities. The added models especially helped ignore (initial tree ensemble 0.827).
- **Avito.** Shifted 4-day targets. Sessions, distinct listings, previous clicks versus historical click propensities, and ad-supply trajectories. Log CTR median via trees and TabPFN (trees alone 0.02930). Soft activity and auxiliary threshold targets improved both user tasks over binary-only trees (0.685 and 0.716).
- **Trial.** Registry attributes, eligibility and title features, out-of-fold graph aggregations, text ridge and semantic nearest-neighbour estimates. Combine trees, a multi-task MLP and TabPFN. Separate *any* significant result from the stricter *all* criterion for site success. For each site, weight the latter by a study-level hazard of reporting results and account for single versus multi-study medians. Model adverse-event rates relative to enrollment, including a recent-era model and an adjustment for increased death reporting. The unadjusted neural/tree blend had validation MAE 32.08.
- **Stack.** Thread and author histories, engagement intervals, votes on questions and answers, profile attributes, badge-specific counts, score thresholds and tenure/reputation estimates. Blend CatBoost, LightGBM and an MLP for users. For votes, replace a purely ordinal sequence of classifiers (0.05654) with an explicit first-vote classifier plus a negative-binomial tail based on boosted Poisson means.
- **H&M and Amazon.** `history.cpp` builds recency, interarrival, basket, price, channel, diversity, trend and peer features with two time-sorted indexes. `shop_nn.py` models monetary distributions with a robust location and many exceedance thresholds; churn combines neural and tree predictions. I compared CatBoost, LightGBM and neural forecasts. For H&M, a relative growth LightGBM (0.03662 vs 0.03950 CatBoost) is blended with two feature views of the neural model. For books, modeling units then multiplying by price and specializing on launch demand from the author's back catalogue helped item LTV. For customer forecasts I added genre mix and the past repeat activity of readers of the same books and authors. For both LTV tasks the neural estimates outperformed the initial tree fits. Additional earlier seasonal checks informed the use of trend features.

## Development results

These are validation scores, not test or leaderboard results.

| Dataset | Task | Metric | Validation |
|---|---|---|---:|
| rel-amazon | item-churn | ROC-AUC | 0.829900 |
| rel-amazon | item-ltv | MAE | 30.583666 |
| rel-amazon | user-churn | ROC-AUC | 0.731167 |
| rel-amazon | user-ltv | MAE | 11.436301 |
| rel-avito | ad-ctr | MAE | 0.028717 |
| rel-avito | user-clicks | ROC-AUC | 0.691179 |
| rel-avito | user-visits | ROC-AUC | 0.719740 |
| rel-event | user-attendance | MAE | 0.231005 |
| rel-event | user-ignore | ROC-AUC | 0.836823 |
| rel-event | user-repeat | ROC-AUC | 0.744178 |
| rel-f1 | driver-dnf | ROC-AUC | 0.743438 |
| rel-f1 | driver-position | MAE | 3.268745 |
| rel-f1 | driver-top3 | ROC-AUC | 0.844601 |
| rel-hm | item-sales | MAE | 0.036015 |
| rel-hm | user-churn | ROC-AUC | 0.719425 |
| rel-stack | post-votes | MAE | 0.056262 |
| rel-stack | user-badge | ROC-AUC | 0.906202 |
| rel-stack | user-engagement | ROC-AUC | 0.910594 |
| rel-trial | site-success | MAE | 0.334560 |
| rel-trial | study-adverse | MAE | 30.188420 |
| rel-trial | study-outcome | ROC-AUC | 0.706633 |

A full development invocation (`--valid`, all seven datasets, no saved training artifacts reused) took 3,315 s on the supplied machine. I checked the 21 arrays for length, dimensionality, finite values and probability ranges, and checked that every supplied training/validation horizon ends by its respective cutoff. The evaluation run has more history and refits the models, so the timing is indicative rather than a guarantee.
