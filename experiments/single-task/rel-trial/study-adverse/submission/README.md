# rel-trial / study-adverse

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. It uses the local TabPFN 3.5 and Kumo Tabular large checkpoints, without internet access. It writes `/work/predictions/rel-trial/study-adverse.npy` in input query order. The package list is in `requirements.txt`; the database is read directly from the supplied Parquet files. Ensemble variants use deterministic offsets from the base seed. Model settings and weights are in `foundation.py` and `network.py`.

From the submission directory, `python validate.py 2020` runs the same pipeline on the official validation table. For additional temporal checks use `python validate.py 2017 2018 2019`.

## Data and model

* Re-aggregate serious events plus deaths for **completed** historical trials through the split cutoff. They share a completion date within each trial. Count people in both categories twice, as in the task. Use the original 365-day grid, also using short studies skipped by the grid (origin at start). There is just one label per historical trial. At test time this includes the 2020 results. The only post-start information used is historical supervision.
* The median label on the 2020 table is 2, the mean is 57, and enrollment spans orders of magnitude. Model the distribution of events **per enrolled participant** and convert back to counts. Rates can exceed 1. Treat whether historical deaths were reported as a reporting-regime indicator; request both categories at inference as in modern reporting. Use separate masked heads for serious events, deaths, and other events in the neural models.
* `features.py` and `clinical.py`: design, eligibility/age, sites and geography, sponsors, MeSH terms, elapsed time, enrollment density, free-text indicators for indications, acuity, therapy, follow-up, and rough clinical hazard/ascertainment scores. `text.py`, `neighbors.py`, `extra.py`: training-only TF-IDF and relational representations; cross-fitted, multi-response ridge regressions and similar historical trial summaries, including exposure, withdrawal and reporting patterns. Neighbors are always from training and exclude self. `sparse_ops.py` uses a fixed-order Triton reduction in the ridge solver to avoid GPU sparse-multiply nondeterminism.
* `network.py`: ordinal MLPs estimate exceedance probabilities. A second version with a learned projection of the sparse trial text and auxiliary outcomes produces five-fold out-of-fold stacking features. All temporal validation rows are outside this whole training process.
* `foundation.py`: blend TabPFN and Kumo quantiles from several feature sets and square-root/log rate transforms, with a small contribution from the dense MLP. Calibrate around the median, a little higher for actively monitored drug trials and lower for some large, less intensively monitored settings. Use context-only fits, no fingerprint feature on TabPFN, training-only caches and fixed-size prediction blocks. All prediction transforms, including `adjust.py`, are per trial. No query set statistics are used.
* `adjust.py` blends in clinical priors for sparse groups, including large cardiovascular outcome trials, cardiac arrest, explicit mortality endpoints and vaccine trials. It guards against scaling small rates to enormous counts on administrative cohorts. COVID studies are separated by prevention vs treatment and inpatient severity; these adjustments are extrapolations informed by the short studies available by the test cutoff, not well covered by annual validation. These are prediction heuristics, not medical risk estimates.

## Model selection

I used the RelBench 2020 validation table and rolled the freeze back to the annual training timestamps in 2017–19. The broad reporting of deaths in these years makes them more relevant than much older data. For each freeze only results available then were used, including for auxiliary learning and encodings. I compared MAE, also inspecting contributions by enrollment range and errors with individual contributions capped as a sensitivity check. No validation labels are needed by `run.py`.

In development on 2020, CatBoost on log counts with study/design metadata gave **39.08 MAE**; adding clinical text flags gave **34.53**. Regressing the square-root rate instead gave **31.02**. Cross-fitted text scores and separate serious/death rate trees got to about **30**, and the ordinal networks and foundation models to roughly **27–28** before clinical adjustments. Sponsor leave-one-out encodings worked poorly. I favored TabPFN for its consistent performance across sizes, with Kumo and the networks for complementary errors. Extra regressions on similar historical trials and stacking were small gains, while the clinical rules had larger but much more variable effects. Exact ensemble weights should not be viewed as finely estimated.

Temporal development results for the selected blend and clinical adjustments (seed 0):

| Freeze | Rows | MAE |
|---|---:|---:|
| 2017-01-01 | 4,038 | 24.90 |
| 2018-01-01 | 3,946 | 29.18 |
| 2019-01-01 | 3,986 | 24.17 |
| 2020-01-01 (official validation) | 3,596 | **24.36** |
| All four, weighted by row count | 15,566 | 25.67 |

The final 2020 run from scratch took about 14 minutes. MAE before the separate clinical adjustment was 26.82. The blend weights are 69% TabPFN, 25% Kumo and 6% standalone ordinal network.

I also checked batch independence using 71 shuffled 2019 validation examples, comparing to the same trials in the full 3,986-row run. I found numerical variation between refits during development and fixed the sparse reduction order and TabPFN memory mode. In the revised checks the feature matrices matched on those rows and both the raw blend and the final counts were identical. The 2017 and 2018 figures above precede the last numerical settings change.

The validation scores were used for selection. A few exceptionally large trials, or cases where enrollment is a count of clusters rather than patients, can move annual MAE by several points. Performance on a new year is therefore uncertain.
