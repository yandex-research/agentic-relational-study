# Temporal validation

These are development scores, not an estimate of Elo. I used the supplied validation rows for model selection and for this report. For each dataset I froze the dated database at the validation cutoff, including for all future origins within F1 validation. Static tables are the ones supplied. Supervised examples come from historical events known at the freeze. I did not roll in observations during the validation period. All validation windows end on or before the test cutoff; `check_validation.py` verifies this for each row.

| Database | Frozen at | Window (days) | Test cutoff |
|---|---|---:|---|
| Amazon | 2015-10-01 | 91 | 2016-01-01 |
| Avito | 2015-05-08 | 4 | 2015-05-14 |
| Event | 2012-11-21 | 7 | 2012-11-29 |
| F1 | 2005-01-01 | 60 position, 30 otherwise | 2010-01-01 |
| H&M | 2020-09-07 | 7 | 2020-09-14 |
| Stack | 2020-10-01 | 91 | 2021-01-01 |
| Trial | 2020-01-01 | 365 | 2021-01-01 |

## Results

Seed 0. Higher is better for AUROC; lower is better for MAE. Different target units make an unweighted mean of these scores uninformative.

| Database | Task | N | Metric | Validation |
|---|---|---:|---|---:|
| rel-amazon | item-churn | 177,689 | AUROC | 0.831534 |
| rel-amazon | item-ltv | 166,978 | MAE | 30.907251 |
| rel-amazon | user-churn | 409,792 | AUROC | 0.736613 |
| rel-amazon | user-ltv | 409,792 | MAE | 11.361411 |
| rel-avito | ad-ctr | 1,766 | MAE | 0.028825 |
| rel-avito | user-clicks | 21,183 | AUROC | 0.707240 |
| rel-avito | user-visits | 29,979 | AUROC | 0.719950 |
| rel-event | user-attendance | 1,961 | MAE | 0.227435 |
| rel-event | user-ignore | 1,961 | AUROC | 0.845893 |
| rel-event | user-repeat | 263 | AUROC | 0.741803 |
| rel-f1 | driver-dnf | 566 | AUROC | 0.699828 |
| rel-f1 | driver-position | 499 | MAE | 3.471128 |
| rel-f1 | driver-top3 | 588 | AUROC | 0.796599 |
| rel-hm | item-sales | 105,542 | MAE | 0.035218 |
| rel-hm | user-churn | 76,556 | AUROC | 0.720996 |
| rel-stack | post-votes | 156,216 | MAE | 0.056223 |
| rel-stack | user-badge | 247,398 | AUROC | 0.906521 |
| rel-stack | user-engagement | 85,825 | AUROC | 0.911689 |
| rel-trial | site-success | 19,740 | MAE | 0.300939 |
| rel-trial | study-adverse | 3,596 | MAE | 29.194383 |
| rel-trial | study-outcome | 960 | AUROC | 0.714246 |

## What changed in development

- Individual driver form alone gave F1 position MAE 4.08, DNF AUROC 0.621, top-three AUROC 0.690. Combining driver, team and preseason information helped all three; the position model also uses a historical tree ensemble (MAE 3.51 on its own). I checked that permuting, subsetting and duplicating validation queries left all three forecasts unchanged.
- Avito click AUROC rose from about 0.696 for direct trees to 0.703 with ordinal networks and 0.707 with auxiliary tasks and ensembling. Ad CTR improved slightly with catalogue and context features. An additional holdout (May 10–14, 2015) showed little change, so I avoided a validation-specific global rescaling.
- H&M last-week sales gave MAE 0.0472. Predicting residuals and using daily sequences both helped. A shopper GRU did not consistently improve the customer model. Product repurchase features and a week-balanced loss did: the combined rolling models averaged 0.7150 vs 0.7141 AUROC over five earlier weekly holdouts with one frozen training split (comparison: a single unaugmented CatBoost).
- For Amazon, predicting zero for every customer gave value MAE 14.14; direct transformed median trees gave about 11.61. I used a joint retention/spend model instead. I also checked market normalization for item value at a 2015-01-01 origin, where it reduced MAE from roughly 40 to 37.
- Event experiments used three weekly offsets. Extra local crowd statistics did not reliably improve repeat attendance across several weeks.
- In Trial, I compared alternative site aggregations at 2019-01-01 as well as 2020-01-01. Softening the median decision when multiple studies might report helped on both. Fine-tuning the clinical encoder did not consistently beat cross-fitted frozen text features.
- For Stack, the profile specialist for users without prior contributions added about 0.0005 to badge AUROC.

Small validation samples, changing calendar effects, highly correlated site labels and heavy-tailed monetary and clinical outcomes all limit how well these comparisons extrapolate. The final run refits on the database through the test cutoff. No test-set metrics are available here.

## Run check

The sequential validation run on one GPU took 6,458 seconds (1 h 48 min, rounded). I re-ran F1 separately after adding the historical position model (12 s); the table uses the updated predictions. Some development experiments ran concurrently on the same machine. The timings are for validation, not a measured test runtime. The independent checker verified all 21 saved arrays against the supplied validation files. Classification outputs are probabilities and regression outputs are in the original task units.
