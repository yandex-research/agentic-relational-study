# rel-f1 / driver-dnf

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the evaluation environment. This refits from the provided parquet files through the January 1, 2010 freeze, then reads the masked queries and writes `/work/predictions/rel-f1/driver-dnf.npy`. No saved fit, network, GPU, or model weights are required. The predictor is deterministic; parameters are in the Python files, versions in `requirements.txt`.

## Approach

The label is **any** `statusId != 1` in 30 days. Even a classified finish one lap down counts. I forecast the complementary event, finishing every race on the lead lap.

* `history.py` and `form.py`: combine relative grid, classified finish and fastest-lap ranks into a pace measure. Estimate driver skill from a regularized system of teammate differences. Use multi-timescale driver and constructor form, incidents, career milestones, age and experience. Carry form across team renamings.
* `paddock.py` and `pedigree.py`: approximate domain priors on team resources, winter transfers, and feeder-series/test-driver background for cold starts. These are hand-specified features, not derived from query IDs or participation patterns. For example, the January 2010 prior uses announcements through December 2009 such as Alonso to Ferrari and Mercedes taking over Brawn. The same cutoff information is used at **all** forecast horizons, not later transfers.
* `model.py`: two ridge models, one using form features and one emphasizing composite car and driver strength. Train on additional historical driver-season examples at horizons 0–3 from winter origins starting in 1986. Only completed pre-cutoff seasons are used. In those historical training examples the first-round team proxies the winter contract; for forecasting there is no such lookup. Weight by starts, recency and proximity of horizon. Predict a blend of pace, within-season pace rank and lead-lap frequency with season fixed effects. Blend the relative scores 55:45, then convert to race probabilities using recent field rates, with shrinkage for low-budget start-ups.
* `exposure.py`: estimate the number and difficulty of races using calendar templates, weekday alignment and historical circuit effects. The two main winter origins also have a first-season planning prior from the FIA calendar announced the preceding December. Later seasons use uncertain, shifted templates, **not** their actual calendars. Average all-clean probabilities over exposure counts with a beta mixture for correlated results. Return one minus this probability. All fitting and reference-field calculations are independent of queries.

## Selection and checks

`python validate.py --rolling --dense --models` reproduces the comparisons below. The 2005 split uses all 566 supplied validation rows. I also used January 1 origins 1996–2009, truncating history and training outcomes before each origin. Score up to 40 windows at 30-day strides, never extending past January 1, 2010. The optional 6-day stride checks sensitivity to date alignment. Rolling figures are unweighted means of split AUROCs, not independent samples.

| Approach | RelBench val | Rolling | Rolling, 6-day stride |
|---|---:|---:|---:|
| Smoothed driver lead-lap rate | .61445 | .65587 | .65698 |
| Race-status logistic regression | .72961 | .74295 | .74575 |
| CatBoost pace regression (seeds 0–3) | .71164 | .74712 | .75067 |
| Ridge on lead-lap frequency alone | .72718 | .74813 | .75137 |
| Selected models, no exposure adjustment | .73188 | .74206 | .74228 |
| Selected models, past calendars only | .73234 | .75495 | .75688 |
| **Final** | **.73161** | **.75490** | **.75745** |

I preferred the regularized pace models over the direct target and tree alternatives on the rolling comparisons. Exposure helped across origins. The planning prior was essentially tied at 30-day strides and helped at the denser stride, so I retained it. Season changes are a major uncertainty: the short 2009 split scored just .54324. `validate.py` also checks the historical window reconstruction against supplied labels, exercises the file-writing entry point on validation, and tests permutation and single-query invariance.
