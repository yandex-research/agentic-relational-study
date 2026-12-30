# rel-event / user-repeat

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment (Python 3.12; direct dependencies in `requirements.txt`). All fitting is from scratch on CPU. The model and optimizer are deterministic; the entry point also sets the NumPy seed and limits BLAS threads. No checkpoints, network, or development files are needed.

## Choice of model

I used the task implementation's definition of a positive RSVP: **yes or maybe**. It is important to distinguish a user who frequently gets invited from one who frequently responds positively. For example, a user with many invitations can have a low response fraction but still regularly have at least one positive in a week. A raw fraction also ties a lot of users with short histories.

- `model.py` estimates repeat log odds from separately decayed counts of positives and other statuses. I partially collapse multiple actions on one day and give an explicit `no` slightly less weight than a passive invitation. I average 14, 21, 35 and 60 day half-lives. The score starts with a smoothed log ratio; two `log1p` terms increase the importance of absolute positive frequency and saturate the penalty for extra invitations at high volume. `population.py` estimates the effective number of weeks of exposure from the local history of event volumes, signups and observed interest activity.
- To improve estimates for short histories, I fit three penalized beta-binomial regressions on historical user-level counts: positive vs other events with and without activity covariates, and positive vs other active weeks. They share information using profile, friendship and local activity features. The score also uses network reach, prior hosting, recency, and how selective the user's recent positive events were relative to the other attendees' usual response rates. This is a fixed, validation-selected combination of the count heuristic and the fitted population scores.
- `run.py` fits a positive-slope logistic calibration on provided past labels (including validation when predicting at the test cutoff). It does not change AUROC. Each input to calibration is computed as of the corresponding historical timestamp. We require an actual positive in the preceding 14 days; the supplied multi-date training table also has some older positives because its lookback is over preceding *rows*. Only completed windows are used.

The population estimates and scores are computed from the database before the masked parquet is opened. Its rows are used for independent key lookups only. The output is `/work/predictions/rel-event/user-repeat.npy`.

## Selection and validation

I compared the November 21 RelBench validation table and ten Thursday cutoffs, September 20 through November 22, 2012. For the latter I made historical examples with the task's single-date rule and users already joined at that time. The database and available training labels stop at the prediction time for each split. The last label interval ends November 29. The weekly column is the size-weighted mean of within-cutoff AUROCs, not a pooled AUC.

| Approach | Official val | Weekly |
|---|---:|---:|
| Historical positive fraction | 0.7005 | 0.6710 |
| Logistic regression, log counts and recency | 0.7370 | 0.7399 |
| CatBoost, history + profile + event aggregates | 0.7353 | 0.7397 |
| ExtraTrees, same feature family | 0.7457 | 0.7382 |
| TabPFN 3.5, blend of compact feature sets | 0.7449 | 0.7344 |
| Decayed counts + exposure model | 0.7528 | 0.7541 |
| **Selected model** | **0.7682** | **0.7641** |

I tried extra training examples at daily offsets for the conventional supervised models and weekly contexts for TabPFN. I also tried broader social/co-attendance aggregates and learning a second-stage tree model on the engineered scores. These did not reliably improve the count-based combination. I favored performance across time because the official validation table has only 263 rows and event volume varies substantially. As a sensitivity check, the selected model averaged **0.7567** across 64 daily cutoffs (overlapping, not independent). These are development results, not estimates from hidden test data.

`python /input/submission/validate.py --daily` reproduces the selected model, history-only and fraction comparisons, checks the single-date labels against the official validation table, and tests independent lookup on a reordered subset with duplicates. Omit `--daily` for only the official and Thursday splits.
