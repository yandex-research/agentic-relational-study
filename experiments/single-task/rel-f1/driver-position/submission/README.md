# rel-f1 / driver-position

**Run:** `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. Dependencies are in `requirements.txt`. No downloads, model files or GPU are needed. The computation is deterministic; the entry point sets the seed from the environment, default 0. `python validate.py` in this directory runs the backtests and checks exact invariance to row order and scoring individual rows.

## Model

The forecast origin is January 1, 2010. The database does not advance between queries. I fit a small probabilistic model to **race-level history**, not a regression on query rows. It separates three sources of variation:

* **Pace.** Normalize starting grids and ranks among classified finishers for field size. For retirements use only the grid to measure pace. `history.py` fits time-weighted ridge regression on differences between teammates and computes driver and constructor form.
* **Equipment and career changes.** `scouting.py` supplies subjective domain features, keyed by names from the static tables. These are my winter assessments, not columns in RelBench: driver pedigree, junior results and backing, team resources, announced deals and likely opportunities. The test snapshot uses information through December 2009, e.g. the Mercedes purchase of Brawn, the drivers announced by the new teams, and GP2/F3 prospects. Uncertain connections get less weight. There is one snapshot per origin, not a series of future lineups. `forecast.py` mixes a near-term car/driver estimate with a longer-term career estimate using horizon, age, experience and potential. Drivers without a scouting grade or GP history have fallbacks.
* **Race outcomes.** `ranks.py` estimates retirement risk from historical seasons, with a logistic speed effect. It forecasts field size, allowing for the four startup projects announced by the end of 2009; their viability and competitiveness are uncertain. Opponents are anonymous reference quantiles, never other queries. I integrate finish and retirement ranks, convolve four races at fixed latent pace, then marginalize over pace. Four is an approximation to a 60-day window. For MAE I use the median, shrunk 40% toward the mean to allow for uncertainty in block length and tail shape.

## Selection

I used earlier frozen January snapshots, with no updates inside a split and only windows ending by the next cutoff. On the official 499-row validation table, a field-center forecast got 3.891 MAE. Database-only models used prior form, grid and result summaries, career, age, teammate and constructor features, with historical winter-to-future training pairs. Ridge and Extra Trees got about 3.63 and 3.62; CatBoost with field/attrition normalization got 3.57. A linear pedigree/seat heuristic improved to 3.28. I chose the rank model with extra attention to young prospects and team-relative pace; learning cross-era corrections to it was unstable. The effective number of independent drivers is small. Prior scales and decay rates are heuristics selected using these backtests, not an independent test estimate.

| Frozen origin | Label years | Rows | MAE |
|---|---|---:|---:|
| 1995 | 1995–99 | 565 | 3.4991 |
| 2000 | 2000–04 | 548 | 2.9576 |
| 2005 | 2005–09 (RelBench val) | 499 | **3.1427** |
| 2007 | 2007–09 (overlapping check) | 320 | 3.0919 |

On RelBench val, MAE was 3.2949 with prior GP results and 2.8973 without. The biggest uncertainties are unannounced car/driver changes, new entrants, and how well the subjective priors transfer to a different competitive era.
