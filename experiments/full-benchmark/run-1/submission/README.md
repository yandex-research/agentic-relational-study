# RelBench v1: temporal features and structured forecasts

Run `python /input/submission/run.py` in the supplied environment. The default is the test refit, writing 21 NumPy vectors in `/work/predictions`. The only inputs are the mounted RelBench files, the masked queries, and the mounted TabPFN 3.5 weights. Nothing needs to be installed or downloaded at runtime. `requirements.txt` lists the main packages; `environment.txt` is the supplied environment's full version list (Python 3.12.3). Configuration is in the Python sources. The launcher limits CPU thread pools, seeds are fixed (base `EVALUATION_SEED=0`), and the seven datasets run serially in separate processes. The large feature matrices are built in scratch space, not shipped with the submission.

To reproduce validation using the mounted data, run `RB_VALIDATE=1 python /input/submission/run.py`. This changes the database cutoff, excludes the validation labels from training, reads validation inputs in place of the masked test input files, and writes `/work/validation`. One or more short dataset names can be appended to run a subset. The validation numbers are model-selection results, not estimates from a separate blind holdout. The test ranking is unknown.

## Design and selection

I used the official temporal validation windows. `common.py` sets the seven pairs of dates, handles the data splits, and has the shared tree/TabPFN training code. During validation, time-stamped database rows are restricted to the validation cutoff; in particular, **the database does not advance between F1 query dates**. Test fitting moves the cutoff once, to the test date. Historical snapshots for transactions and forum activity use the history as of the snapshot. Static attributes use the provided database tables. Supervised learning uses either the label tables (training plus validation for test refits) or labels computed from the truncated logs. The design is inductive: aggregates are over database records, not query batches. Forecasts use individual feature vectors (including the requested date in F1), not other requests. No cross-task query matching is needed. TabPFN uses a fitted training-context cache without grouping or fingerprint features. The direct study predictors only need to evaluate the requested feature vectors, in fixed-size blocks padded from training inputs. I checked the classifier and regressor on historical data by changing the surrounding rows and reversing the input order.

- **Amazon**: model both sides of the review graph. Features include timing and bursts, distinct active days, review language, author/genre trends, prices, and prior reader retention. I compared histogram boosting with small neural nets on rank and continuous transforms. For books I fit median volume in units of catalogue price, both directly and relative to a recent-review forecast. Rolling quarterly checks also showed a tendency to overshoot established titles, so I shrink their forecasts moderately. For customers, a hurdle model beat direct absolute-error fitting: predict churn, estimate conditional spend quantiles given activity, then invert the mixture CDF at 0.5.
- **Avito**: form training windows at daily origins with the full four-day horizon. Use session, visit, search, price, category, device, advertising and time-of-day statistics. Compare short vs full history, and predict auxiliary activity levels as well as binary outcomes. For CTR, forecast median log ratios using exposure trends, positions and historical CTR. TabPFN helped in the CTR blend but did not improve the user tasks.
- **Event**: use rolling weeks for training, with user, local community, friendship and past RSVP aggregates. I compared boosted trees to TabPFN using non-overlapping labels in each in-context sample. I pooled data for attendance and repeat, using a median decision for attendance. Log invitation-count prediction added useful information to direct ignore classification.
- **F1**: use a preseason projection. It combines pre-cutoff pace, performance relative to teammates, reliability and points with subjective constructor/driver ratings and winter transfer expectations at the two respective cutoffs. The input priors are in `f1.py`; they express domain judgments, not subsequent results. Car strength matters most near the forecast origin, with more shrinkage and weight on driver skill at longer horizons. Seasonality uses a smooth historical race-date density, not a future calendar. These forecasts outperformed simple recency-weighted driver history.
- **H&M**: forecast from a daily article panel with channel-specific sales velocity, lifecycle, markdowns and product-family trends. I compared lagged sales, direct trees and forecasts relative to a moving baseline, including an auxiliary market-share model scaled back with recent turnover. The churn model uses basket, price, assortment, channel, gap and frequency features.
- **Stack**: build shared user and question snapshots, including contributions, edits, answers, inbound reactions, score and approximate reputation/achievement thresholds. Blend boosting and small feed-forward networks, plus auxiliary classifiers by badge family (views, Yearling, votes, and other). For votes, separately estimate upvote incidence and the conditional count tail; blend with a neural negative-binomial survival function and take a median rather than a mean.
- **Trial**: combine design, eligibility, scale, clinical terms, graph neighbors and cross-fitted TF-IDF regressions. Text models are fit on historical labels; cross-fitting and leave-self-out summaries generate training features, not validation scores. For adverse events I compared log counts and enrollment-adjusted rates. Site success uses a different study label from study outcome (all vs any significant primary analyses). I model the hazard of reporting and use it to pool candidate trial success probabilities at each facility, with a sharper median decision for small sites.

## Validation results

These are scores against the supplied validation tables (higher AUROC and lower MAE are better). I used score comparisons, including on earlier quarters for Amazon, to choose feature sets, model mixes and shrinkage. For example, on H&M the previous week's sales gave MAE 0.047215, versus 0.035545 below. On Amazon user value the direct boosted absolute-error model gave 11.845. Splitting badges into auxiliary tasks and blending with the joint model improved Stack user-badge from 0.9063 to 0.9076.

The final uncached validation checks ran as two successive launcher invocations (`event trial stack hm amazon`, then `avito f1`), taking **5,854 seconds combined** on this machine. Both exited successfully. I checked all 21 saved arrays for length, one-dimensional shape, finite values and valid probability ranges, and rescored them. This is measured validation time, not measured test-refit time. GPU libraries may show small numerical differences or reduce inference chunk sizes under memory pressure.

| Dataset | Task | Metric | Validation |
|---|---|---|---:|
| rel-amazon | item-churn | AUROC | 0.829733 |
| rel-amazon | item-ltv | MAE | 31.169676 |
| rel-amazon | user-churn | AUROC | 0.713296 |
| rel-amazon | user-ltv | MAE | 11.500339 |
| rel-avito | ad-ctr | MAE | 0.028726 |
| rel-avito | user-clicks | AUROC | 0.700472 |
| rel-avito | user-visits | AUROC | 0.719799 |
| rel-event | user-attendance | MAE | 0.228965 |
| rel-event | user-ignore | AUROC | 0.853937 |
| rel-event | user-repeat | AUROC | 0.729406 |
| rel-f1 | driver-dnf | AUROC | 0.735265 |
| rel-f1 | driver-position | MAE | 3.323184 |
| rel-f1 | driver-top3 | AUROC | 0.834961 |
| rel-hm | item-sales | MAE | 0.035545 |
| rel-hm | user-churn | AUROC | 0.720764 |
| rel-stack | post-votes | MAE | 0.056307 |
| rel-stack | user-badge | AUROC | 0.907643 |
| rel-stack | user-engagement | AUROC | 0.910252 |
| rel-trial | site-success | MAE | 0.289561 |
| rel-trial | study-adverse | MAE | 30.400790 |
| rel-trial | study-outcome | AUROC | 0.709881 |
