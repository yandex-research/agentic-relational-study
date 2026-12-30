# Temporal panels for RelBench v1

`run.py` is the single entry point. In the supplied Python 3.12.3 environment:

```sh
EVALUATION_SEED=0 python /input/submission/run.py
```

This processes the seven databases sequentially on one GPU, with fresh scratch directories in `/work`. It writes one 1-D numeric array per task in `/work/predictions/rel-<dataset>/<task>.npy`. It uses local Parquet files directly (no RelBench download) and the provided `/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors` checkpoint. No installation or network access is needed. See `requirements.txt` for package pins and `environment.txt` for the supplied environment including transitive dependencies. The seed defaults to zero. Ensemble seeds are fixed offsets from that seed. Model settings and feature windows are in the dataset modules; shared settings are in `common.py`, `neural.py` and `run.py`.

For validation, run `python run.py --val` in the submission directory, optionally followed by dataset suffixes, e.g. `--val f1 event`. This writes `/work/validation` and prints scores instead of reading masked queries. `common.DATES` holds the validation and test cutoffs. The validation run freezes all timestamped tables at the validation cutoff, including for F1's multi-year forecasts. The evaluation run advances the cutoff and includes the validation period in the available history. Additional supervised origins use only completed windows. Query rows supply keys and times, not training, normalization or features about other queries. TabPFN uses a fitted training context and scores database catalogues, with no group aggregation or row fingerprinting. Predictions are looked up in input order.

## Design and selection

I used validation AUROC for classification and MAE for regression, with earlier temporal checks for selected tasks. These are development scores, not held-out test results. I compared model families and target transforms, and generally kept blends where the errors differed. For sparse or strongly skewed regression I targeted medians rather than simply forecasting the mean.

- **Amazon:** Frequency, spacing and bursts of reviews, review style, verification, stable database-key cohorts, two-hop reader/product statistics, release profiles, author/category and book metadata. A tree model alone on recent quarterly origins got about 0.730 user-churn AUROC; acquisition-cohort features and an ordinal network helped. A recent-volume item-LTV reference gave 47.65 MAE. I switched to predicting counts relative to a baseline, combining raw and traffic-normalized models with an ordinal network, and fitting a separate cold-start model. Reader spend uses both a survival curve over spending thresholds and a log-ratio regressor.
- **H&M:** For churn, combine the customer panel with a GRU over daily baskets and a tree model. For sales I compared recency extrapolation (0.0480 MAE) to forecasting log residuals of sales and market share by channel. The latter models use discount, launch, variant, stockout and trend signals. I checked the demand scale on earlier weekly origins too.
- **Stack:** Propagate answer, vote, edit and comment histories to questions and users. Estimate reputation, anniversaries, badge thresholds and view-milestone progress. For upvotes, blend an ordinal network and Poisson models including an exposure offset for active threads (all-zero baseline 0.06169 MAE).
- **Avito:** Construct overlapping daily origins for the four-day targets. Model sessions, response propensity, devices and ad opportunities. Auxiliary ordinal labels helped compared with only training a direct classifier (about 0.687 clicks, 0.711 visits). For CTR, combine log-rate models with a Poisson opportunity model using historical CTR and a TabPFN median. I also checked the exposure adjustment on pre-validation windows.
- **Event:** Estimate invitation rate, status propensity, friends' and co-attendees' activity, event size and interest history. Combine tree ensembles on broad and reduced feature sets. Use a specialized model for recent attendees alongside the general attendance model. I tested extra graph features and a tabular foundation model; neither consistently beat the selected approach.
- **F1:** Fixed preseason rating model using driver/constructor pace, teammates, experience, age, seasonality of race frequency, and domain priors about offseason moves and grid changes already announced by the respective Jan 1. `MOVES` maps changes to *previous* car programs, not future race entries. No race updates within validation or test. Compared with relying mainly on drivers' own form (3.92 position MAE); checked age and shrinkage on older preseason splits as well.
- **Trial:** Trial-start text, design, enrollment, conditions, interventions, sponsors and facility structure. Add cross-fitted graph and TF-IDF ridge features and leave-one-out text neighbors. They improved study-outcome AUROC from about 0.690 to 0.708 with CatBoost before blending. Fit separate any-significant and all-significant primary analysis classifiers. For sites, combine the latter probabilities over open studies using a model of readout timing and a smoothed conditional median. For adverse counts, fitting serious events and mortality separately addressed a historical reporting change; a direct log-count model gave 35.6 MAE. I checked the approach on 2018 and 2019 cutoffs too.

## RelBench validation

The seed-0 clean end-to-end validation run on the supplied machine took 4,066 s (about 68 min). I then hardened the clinical text neighbor calculation against differences in parallel floating-point summation by using fixed-point TF-IDF weights for that calculation, and reran the trial module twice. The three trial scores agreed to eight decimal places across those runs. As with other parallel numerical software, last-bit variation is possible. The table uses the final version for each task. All arrays were checked for length, dimensionality and finite values, and all binary outputs for range. Actual evaluation time and ranking are unknown.

<!--RESULTS-->
| Database | Task | Rows | Metric | Score |
|:--|:--|--:|:--|--:|
| rel-amazon | item-churn | 177,689 | AUROC | 0.824706 |
| rel-amazon | item-ltv | 166,978 | MAE | 30.829081 |
| rel-amazon | user-churn | 409,792 | AUROC | 0.736841 |
| rel-amazon | user-ltv | 409,792 | MAE | 11.366698 |
| rel-avito | ad-ctr | 1,766 | MAE | 0.028367 |
| rel-avito | user-clicks | 21,183 | AUROC | 0.703218 |
| rel-avito | user-visits | 29,979 | AUROC | 0.719485 |
| rel-event | user-attendance | 1,961 | MAE | 0.231515 |
| rel-event | user-ignore | 1,961 | AUROC | 0.851002 |
| rel-event | user-repeat | 263 | AUROC | 0.736937 |
| rel-f1 | driver-dnf | 566 | AUROC | 0.680898 |
| rel-f1 | driver-position | 499 | MAE | 3.628717 |
| rel-f1 | driver-top3 | 588 | AUROC | 0.771273 |
| rel-hm | item-sales | 105,542 | MAE | 0.035935 |
| rel-hm | user-churn | 76,556 | AUROC | 0.719716 |
| rel-stack | post-votes | 156,216 | MAE | 0.056025 |
| rel-stack | user-badge | 247,398 | AUROC | 0.906673 |
| rel-stack | user-engagement | 85,825 | AUROC | 0.909641 |
| rel-trial | site-success | 19,740 | MAE | 0.314076 |
| rel-trial | study-adverse | 3,596 | MAE | 30.391546 |
| rel-trial | study-outcome | 960 | AUROC | 0.712615 |
