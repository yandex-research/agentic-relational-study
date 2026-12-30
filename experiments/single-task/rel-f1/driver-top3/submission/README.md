# rel-f1 / driver-top3

**Entry point:** `python /input/submission/run.py`. The evaluator supplies the
masked Parquet file. The script writes a float64 vector to
`/work/predictions/rel-f1/driver-top3.npy`. CPU only; no downloads, checkpoints
or cached fitted objects. The fit is deterministic. `EVALUATION_SEED` defaults
to 0; optional experiments also use 0. See `requirements.txt` for versions,
`model.Config` for the projection settings and `paddock.py` for domain priors.

## Approach

A forecast has to work several seasons beyond one frozen database. I split
qualifying pace into driver and car contributions rather than carrying a
driver's previous results over to a different car.

* `data.py` joins qualifying and results. Historical grid position is a noisy
  substitute where qualifying is missing, particularly before 2003. The pace
  response combines field-normalized qualifying, finish and fastest-lap ranks
  (70/18/12), falling back to qualifying for retirements.
* `model.py` fits recency-weighted robust ridge regression to 12 past seasons
  with driver and team-season effects. It adjusts for experience and ageing.
  Recent car form uses residual pace after accounting for the drivers.
* The model uses **subjective F1 domain knowledge**, not just the Parquet
  tables. Each January snapshot has one-lap talent priors, a short-term design
  grade and a longer-term engineering/resources grade, winter seat changes
  and some junior/test-driver links. For the final model the reference point
  is the end of 2009, e.g. the Mercedes purchase of Brawn and Alonso's Ferrari
  move. These inputs are fixed throughout the forecast; later seats, results
  and calendars are not supplied. Drivers without an assessment or F1 history
  get defaults. `paddock.py` lists the assumptions.
* The score projects the car and driver separately, with small adjustments for
  adaptation and expected racing opportunities (past calendars, including
  whether the next 30 days span four or five Saturdays). Longer leads have
  reduced score dispersion. A monotone logistic calibration is fitted using
  earlier frozen forecasts against completed 30-day outcomes. The final fit
  uses history through 2009, including the validation era. Nothing is fitted
  on the queries. Each prediction uses only that row and the frozen model.

## Selection and checks

Run `python validate.py` from this directory. AUROC, pooled within each split:

| Frozen Jan 1 | Rows | Last season top-3 rate | Without junior/factory links | Final |
|---|---:|---:|---:|---:|
| 1998 | 574 | .80335 | .93166 | .93166 |
| 2002 | 539 | .81694 | .91291 | .92874 |
| **2005, RelBench val** | **588** | **.60158** | **.84491** | **.90860** |
| 2007 | 526 | .65344 | .82816 | .84939 |

Other than RelBench val, these are three-year backtests with non-overlapping
30-day windows within each split, using the grid proxy if needed. The 2007
split overlaps the tail of RelBench val. These are selection scores, not blind
estimates: relatively few distinct drivers, subjective priors and occasional
large changes in the competitive order make generalization uncertain.

I tried logistic regression and CatBoost on career, recent, peak, team and
team-mate features (around .70 and .71-.72 on RelBench val; `python baseline.py`
reproduces a comparison). Blending them into the pace model hurt validation.
I varied shrinkage, form, affiliation, calendar and career weights across the
splits. Strong scouting shrinkage and the technical outlook were helpful:
using measured car form alone for the initial car estimate gave .83797 on
RelBench val. I kept calendar effects small as they helped some splits but
were nearly neutral overall. The validation script also checks row-order and
subset invariance and runs the full file-to-file path with masked validation
queries.
