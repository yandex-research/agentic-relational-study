# rel-trial / study-outcome

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. The default action trains from scratch at 2021-01-01 and writes `/work/predictions/rel-trial/study-outcome.npy`. Use `python run.py --validate` for the official 2020 validation table, or e.g. `python run.py --validate 2018` for an earlier year. `requirements.txt` lists package versions. The only pretrained model is the supplied `tabpfn-v3.5-20260909.safetensors` checkpoint. There are no downloads or saved training artifacts. Model parameters, weights and seed offsets are in `model.py`; `columns.py` lists the feature sets.

## Method

I modeled the benchmark's **minimum valid primary p-value ≤ .05**, not necessarily clinical benefit. Many arms, multiple tests, an easily moved biomarker or a comparison to baseline can all make this target more probable. I used the dates on the supplied tables (including the registry text available on study rows); this is not intended as a real-world prospective medical forecast.

* `data.py` filters the dated tables at the split origin. I added historical trials that started and finished between grid origins. For these additional training examples I used study start as the prediction date and the recorded completion as the end of the training window (at most 365 days). All the trial's results have that date. I used 13,104 labeled studies at validation and 14,146 at test, including the official train and, for the latter, validation labels.
* `features.py`, `clinical.py`, `expert.py`, `pharm.py` and `setting.py` describe design, sites, recruitment intensity, stated vs actual enrollment, controls, plausible endpoints, and drug-class/indication matches. The hand-designed risk scores are input features, with a small log-odds correction for e.g. academic trial setting, uncertainty, recruitment and mechanism.
* `history.py` and `cohort.py` compare to the broader registry of studies started by each example's timestamp. `precedent.py` retrieves **earlier** results with text, design and entity similarities. In addition to successes, I used strength, fraction significant, non-primary evidence and a rough power extrapolation to the new sample size.
* `transfer.py` produces multivariate kernel ridge predictions from textual, clinical and relational similarities. Sorting the support by result date and masking the triangular solves gives a separate, historical-only forecast at each origin. The IDF and scaling references use fixed early database history. Queries do not enter any fitted support, preprocessing reference or calibration. Query blocks in model inference are padded to a fixed size; the TabPFN context is fitted and cached on training rows only.
* TabPFN classifiers split the positives into two tiers at p = .001 and sum their probabilities. I blended this with ordinary binary classifiers, regression on a smoothed evidence target, seed-averaged CatBoost and the kernel forecast. The scores use three feature lists of different widths. All contributions are fixed, not ranked or normalized over the prediction batch.

## Selection

I used the 2020 RelBench validation table and rolling one-year backtests on the 2014–19 RelBench origins. Each split uses only results known at its start and an expanding training set. I looked at annual AUROC, its mean across these seven origins, and performance in recent years and for industry vs other sponsors. The following are development scores (rounded); the intermediate models are not needed to run the solution.

| Model / feature stage | Mean annual AUROC | 2020 AUROC |
| --- | ---: | ---: |
| CatBoost, structured design and recruitment | .675 | .668 |
| + clinical text flags and indication features | .699 | .696 |
| + initial sponsor / results history features | .717 | .712 |
| Kumo Tabular, enriched clinical features | .719 | .716 |
| TabPFN binary, enriched clinical features | .729 | .719 |
| TabPFN three classes, compact features with kernel and power estimates | .737 | .732 |
| **Submitted ensemble and log-odds correction** | **.7397** | **.7345** |

I retained the three-class model as the largest contributor because it improved both rolling and validation AUROC. The regression and binary models made somewhat different errors, so I gave them smaller weights rather than optimizing many weights against one year. The small final corrections improved the rolling mean from .7376 to .7397. I also tested a regularized neural net, extra drug-name pipeline counts and models of auxiliary endpoints/dropout; these did not reliably improve the blend enough to retain.

The rolling mean uses cached, as-of features. I separately ran the submission from scratch against masked validation queries and the 2020 snapshot. It produced 960 probabilities in order in about 7 minutes; the last column reports this run for the final model. There were small numerical differences from the cached backtest (.7347 for 2020). The validation years were used for development; these are not test scores.
