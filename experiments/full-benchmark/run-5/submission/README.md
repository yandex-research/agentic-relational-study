# Temporal panels for RelBench v1

## Reproduction

Use the supplied Python 3.12/CUDA environment with one 80 GB GPU. The entry point runs all seven databases in sequence, starting a fresh process for each.

```sh
EVALUATION_SEED=0 python /input/submission/run.py
```

This writes 21 numeric, one-dimensional arrays under `/work/predictions/rel-<dataset>/<task>.npy`. No network access or precomputed feature caches are needed. `requirements.txt` pins the direct dependencies. Weights come from the supplied TabPFN 3.5 checkpoint (`/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors`) and NVIDIA Kumo Tabular large checkpoints (`/input/models/kumo`, via the local `/input/models/hub` cache).

To reproduce the validation results instead, run:

```sh
EVALUATION_SEED=0 python /input/submission/run.py --val
python /input/submission/score_validation.py
```

Use `/work/submission` in place of `/input/submission` during development. For a single database, e.g. `python /work/submission/trial.py --val`. The validation scorer checks shapes, finite values and ranges, and prints the table below. `common.py` contains cutoffs, seed handling and common learner settings. The individual database and fit modules specify feature windows, model hyperparameters and ensemble coefficients. Model seeds are offsets from the run seed. Parallel reductions, GPU kernels and library-level randomness can produce small differences.

## Experimental report

I froze each database at the validation cutoff, filtering timestamped rows before computing features. The validation → refit dates are Amazon 2015-10-01 → 2016-01-01, Avito 2015-05-08 → 2015-05-14, Event 2012-11-21 → 2012-11-29, F1 2005-01-01 → 2010-01-01, H&M 2020-09-07 → 2020-09-14, Stack 2020-10-01 → 2021-01-01, and Trial 2020-01-01 → 2021-01-01. Static relations are available throughout. Most training labels are computed from historical events in the following window, allowing extra training dates. Label windows end no later than the freeze. I used the official validation labels for evaluation and model selection, not for fitting at the validation cutoff.

At evaluation the freeze moves forward and the models are refit from scratch. Forecasts are computed on database populations defined without the masked tables, then gathered by entity key. F1 applies a fixed forecast function to each driver's ID and date. No features use the set or order of masked queries.

* **Amazon**: review style, review-day gaps, reader cohorts, trajectories of related books and release/author effects. Predicting residuals around decayed review counts worked better than direct log-count regression. I used two decay baselines, a neural regressor, TabPFN for active titles and Kumo for cold starts. For reader value, tabular and last-32-review networks estimate tail probabilities anchored by a separate churn estimate, so the median can be zero. I also tested a hashed review-word encoder; it overfit and I left it out.
* **Avito**: session lengths, repeat views, channel ratios, prior exposure and ad delivery curves. I blended full-window estimates with models also trained on shorter, more recent windows. I checked several historical dates, including May 10–14, because traffic shifted sharply. The click model improved from 0.6965 AUROC to 0.7024 with Kumo and to 0.7041 with the expanded session ensemble. I modeled CTR on a log scale to limit sensitivity to outliers; creative-title and impression-rate features helped over multiple splits.
* **Event**: boosted trees, TabPFN and Kumo on RSVP histories, event sizes, locale, friends and co-attendees. I trained the repeat scorer on a broader pool of historical attendees and thresholded the probability of attendance to estimate a count median. Recomputing friend summaries at the historical dates and including invitation timing relative to signup helped the ignore task; gains were less consistent for attendance.
* **F1**: a long-range preseason forecast, not updated between evaluation dates. Subjective pace priors use knowledge available entering 2005 and 2010 respectively (established drivers, team resources, announced transfers, junior-series form), with a default for unfamiliar drivers. I mapped pace to expected position, qualifying and full-distance probabilities. Lapped cars count against finishing. Adjusting the 60-day position forecast for recent retirement rates and shrinking it toward midfield with forecast horizon lowered validation MAE from 3.519 to 3.399.
* **H&M**: channel-specific velocity, releases, color variants, markdowns and basket histories. The last-32-purchase encoder complemented the trees for churn. For sales I compared normalized and direct log targets and a dense network. A multiscale daily convolutional forecast of two-channel sales improved the tree blend from 0.03597 to 0.03562 MAE.
* **Stack**: features include edit and response histories, thread-level vote curves, tenure, approximate reputation, progress towards repeatable badges and previous view milestones. I blended boosted trees and dense nets for users. For post votes I compared a broad ordinal model to focusing on active threads and new posts. The latter combines integer tail probabilities, a Poisson model and Kumo estimates of vote-count residuals.
* **Trial**: design, enrollment, condition, intervention, eligibility, follow-up, and site/sponsor features. Text ridge predictions, smoothed graph encodings and protocol-similarity kernels are cross-fitted within the historical labels. I compared boosted models, TabPFN and Kumo, also checking 2018 and 2019 starts. Kernel features improved outcome AUROC on all three starts. I modeled adverse-event rates on an asinh scale rather than raw counts. Site success uses a reporting-hazard model to combine open protocols and predicts the stricter *all* primary tests criterion rather than *any*. A near-median decision performed better than a site mean.

## Results

The seed-0 validation run rebuilt the features and models in **5,462 seconds (1 h 31 min)** on the supplied GPU system. Peak process RSS was 33.8 GiB. All 21 validation arrays passed the shape, value and probability checks. This timing is for the validation cutoffs, not a measurement of the final refit.

Higher AUROC and lower MAE are better. These are development results after model selection, not test scores or an estimate of leaderboard Elo.

| Database | Task | Metric | Validation |
|---|---|---|---:|
| rel-amazon | item-churn | AUROC | 0.831123 |
| rel-amazon | item-ltv | MAE | 30.313808 |
| rel-amazon | user-churn | AUROC | 0.734638 |
| rel-amazon | user-ltv | MAE | 11.404464 |
| rel-avito | ad-ctr | MAE | 0.028510 |
| rel-avito | user-clicks | AUROC | 0.704125 |
| rel-avito | user-visits | AUROC | 0.720587 |
| rel-event | user-attendance | MAE | 0.232024 |
| rel-event | user-ignore | AUROC | 0.855408 |
| rel-event | user-repeat | AUROC | 0.736647 |
| rel-f1 | driver-dnf | AUROC | 0.687873 |
| rel-f1 | driver-position | MAE | 3.399082 |
| rel-f1 | driver-top3 | AUROC | 0.792299 |
| rel-hm | item-sales | MAE | 0.035625 |
| rel-hm | user-churn | AUROC | 0.720104 |
| rel-stack | post-votes | MAE | 0.056134 |
| rel-stack | user-badge | AUROC | 0.906972 |
| rel-stack | user-engagement | AUROC | 0.910917 |
| rel-trial | site-success | MAE | 0.293581 |
| rel-trial | study-adverse | MAE | 27.980996 |
| rel-trial | study-outcome | AUROC | 0.716095 |
