# rel-event / user-ignore

**Run:** `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. The code is deterministic, CPU-only, and needs no downloads or saved models. Versions are in `requirements.txt`. Output is `/work/predictions/rel-event/user-ignore.npy`. All fitting and scoring on the Nov 29 database finish **before** the query file is opened. Its `user` column is used solely to gather the already computed probabilities, in order.

## Method

The label is about the number of `invited` statuses, not simply the fraction of invitations ignored. The task's historical labeled examples are active user-weeks. I modeled the probability of at least three ignored invitations conditional on some activity, with separate count estimates for ignored and other attendance records.

* `history.py` builds time-limited snapshots. `regions.py` estimates broad local markets using profile text, language, time zone, event coordinates, friendships and shared audiences. Different markets have very different amounts of observed event history.
* `counts.py` uses a discounted Gamma-Poisson update and overdispersed negative-binomial forecasts. The effective exposure accounts for changes in local volume, including weak adjustments from signups and timestamped interest logs. Near-duplicate audiences are downweighted for estimating an individual's rate. To model invitation bursts, I also estimate how often past recipients with activity in only one historical week had multiple invitations that week. This helps users with little or no history.
* `features.py` adds a profile-based rate fit to past activity in each market, plus social and temporal features. In particular, total friend-list size is distinct from the number of links to other known users. `model.py` fits regularized logistic corrections to the count-model log odds. Market-week intercepts and slopes absorb temporary shocks during fitting; only shared coefficients transfer. Auxiliary thresholds of two and five invitations give related estimates of individual propensity. Corrections are shrunk for sparse or burst-dominated histories.

## Development and selection

I generated historical examples directly from `event_attendees` for users present by each simulated date `t`, using `(t, t + 7 days]`, grouped by user, with at least one record and target `sum(status == 'invited') >= 3`. This reproduces all 1,961 official validation labels. Each feature snapshot uses data at or before `t`. Training windows end by the evaluation split's start. The final fit uses three weekly grids starting back from Nov 22, Nov 21 and Nov 19, thus including the official validation period for refitting. Each grid goes back to late July. The same relative schedule is used in validation.

I tried counts and ratios, logistic regression, CatBoost, TabPFN 3.5, audience recurrence prediction and several count priors. For example, a CatBoost ensemble of history/profile/relational variants got 0.8358 on official validation and 0.9044 over the Thursday splits; a TabPFN run with market and history features got 0.8349 and 0.9002. The count model did better, particularly when large invitation campaigns reached people with little previous activity. I used the small supervised corrections because they improved the average across weeks without much loss on the official split. I did not retain the foundation model or trees.

`python /input/submission/validate.py` reproduces these selected-model AUROCs (unweighted means across dates):

| Validation cutoff(s), 2012 | 24-day exponentially decayed ignored count | Count model | Final |
|---|---:|---:|---:|
| Nov 21, official | 0.827467 | 0.886106 | **0.885432** |
| Eight Thursdays Oct 4–Nov 22 | 0.903958 | 0.913877 | **0.917645** |
| Four Thursdays Nov 1–22 | 0.895365 | 0.919875 | **0.921197** |

I also checked intervening dates. These are development results, not independent test estimates: the official validation week overlaps the Nov 22 split. The main source of variation is the timing of mass invitations. The final model ranged from 0.8445 to 0.9540 across the eight non-overlapping Thursday windows.
