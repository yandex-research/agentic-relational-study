# rel-event / user-attendance

Run `python /input/submission/run.py` (or `python submission/run.py` in development with the evaluation query file available). The entry point writes `/work/predictions/rel-event/user-attendance.npy`. Python 3.12; direct dependencies are pinned in `requirements.txt`. Default seed 0 (`EVALUATION_SEED`). All models, features and augmentation are deterministic and CPU-only, with no external assets. The configurations are in `model.py`.

## Approach

For MAE I estimate a conditional median. There are far more zeros than nonzeros, and a few very high counts. I fit separate penalized logistic models for reaching 1, 2 and 3 attendances, enforce nested probabilities, then count thresholds at or above 0.5. I cap at 3 because higher conditional medians are very poorly supported. The first decision accounts for most of the improvement.

- Features distinguish `yes`/`maybe`, explicit declines and unanswered invitations. They include smoothed response rates by event and active week, lagged counts, recency, exponentially decayed and burst statistics, prior hosting, app interest with/without invitations, friend degree, profile and market interactions. An expanded model adds graph clustering and friend summaries, and prior event audience size and response mix, including attendees without linked user IDs.
- The first log-odds offset blends event-level and weekly historical evidence. I used broad tendencies observed in the development cohorts as priors, e.g. prior interest in the absence of an invitation is more encouraging than many unanswered invites. I shrink the learned corrections strongly toward this offset. The ensemble includes fits that give greater weight to users with some affirmative history, where the 0/1 decision is often close. For the rarer thresholds I use a simpler offset and blend a history-only model with a profile model.
- Event volume varied considerably and declined late in the sample. I tested random thinning of historical **training** weeks and use its analytic expectation (roughly 80–86% retention). This adjusts training weights and targets using the historical total and positive counts, without requiring a future exposure count at prediction time.

## Time protocol and selection

At each split, load a fresh database frozen at the prediction origin. Use the profiles and friendship graph available then, including pre-registration RSVP histories of these users. Construct training labels on three staggered weekly grids starting in July, using exactly the task's `(t, t + 7 days]` rule. Only complete windows ending by the split cutoff are used. Dynamic features for each training example stop at `t`. At evaluation refit through 2012-11-29. Score the entire users table before opening the query file; only the final lookup uses queries.

`python submission/validate.py` evaluates the official 2012-11-21 validation table. `python submission/validate.py --rolling` also evaluates 35 daily origins, Oct 19–Nov 22 inclusive, on users registered by each origin. These windows overlap; the pooled scores are for model selection, not independent test estimates.

| Method | Official validation MAE | Pooled rolling MAE |
|---|---:|---:|
| Always zero | 0.25752 | 0.31998 |
| Predict 1 if `(past positives + .25)/(past rows + 1) > .5` | 0.23508 | 0.29462 |
| CatBoost classifier on history, user and app features | 0.22794 | 0.28542 |
| Main ensemble, 0/1 decision only | 0.22591 | 0.28170 |
| **Submitted, all thresholds** | **0.22642** | **0.27922** |

I also tried LightGBM, TabPFN 3.5, Kumo Tabular and neural pooling of RSVP sequences. None provided a reliable gain over the regularized models. Some single models or dropping the higher thresholds did slightly better on the official week alone. I favored performance across the rolling origins, including Thursday starts like the test cutoff, over optimizing a handful of decisions on that one week.

On just the five non-overlapping Thursday windows (9,755 rows), the submitted system scored 0.27309 vs. 0.31235 for zero. I also ran the entry-point logic with the validation cutoff and masked validation rows, then shuffled, subsampled and duplicated the rows to verify query-independent lookup.
