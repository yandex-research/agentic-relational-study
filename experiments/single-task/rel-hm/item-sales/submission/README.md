# Weekly H&M article revenue

Run `python /input/submission/run.py` in the supplied environment. The script uses
`EVALUATION_SEED` (default 0), Python 3.12.12 and the packages pinned in
`requirements.txt`. Model settings, weights and seed offsets are in `train.py`.
It trains from scratch, caching intermediate date snapshots only in a temporary
directory under the working directory. GPU CatBoost reductions need not be
bitwise deterministic. `python run.py --validate` instead repeats the pipeline
with transactions stopped at 2020-09-07 and reports MAE on the validation table.

## Approach

* Reconstruct examples on rolling origins from the transaction table. Day `t`
  includes that day's transactions, and the label uses `t+1` through `t+7`.
  The two channels have very different dynamics. I used separate time series
  for the store-like and online-like channels, including velocity and trend at
  multiple scales, launch dates, prices/markdowns, interruptions in availability,
  other colour variants, and shifts in similar categories. Basket features
  include single-item orders, buying multiple copies (a possible size-availability
  signal) and how unusual an order is relative to that shopper's history.
* Build a prior from traffic-adjusted unit velocities times smoothed selling
  prices. Give more weight to the last few days online, and account for partial
  history on newly launched styles. Fit the median of a log sales ratio to
  this prior, with one unit of price added for stability near zero. During
  **training only**, normalize the responses to typical channel traffic, and
  in most models partly remove week-specific shocks measured on comparable
  products. Reapply a market estimate using only history at the forecast origin.
* Blend MAE CatBoost and LightGBM with small residual MLPs trained on multiple
  quantiles around the median. Shift the sampled origin dates between models,
  thin out very slow sellers and emphasize similar retail seasons. Make modest
  adjustments for launch-day underprediction and for changes in the mix of
  warm-weather vs heavy clothes. For small predictions partially round to
  multiples of an estimated unit price.
* Most articles inactive for four weeks get zero. For never-sold articles,
  a separate hurdle model uses catalog features, related recent introductions
  and trailing launch rates. A positive median requires a launch probability
  above 1/2. This component affected very few validation predictions.
* Prediction is over the article database. The query file is used only at the
  end to look up individual results in request order.

## Selection

I used the official validation week and also walked the forecast origin
through recent Mondays. For example, I trained through Aug 24 and evaluated
Aug 24, Aug 31 and Sep 7 as separate origins with that model held fixed and
features rebuilt only through the respective origin. No response was used
until its full horizon elapsed. For the final refit, labels through Sep 14
are available, including the validation outcomes.

Validation MAE (lower is better; all articles, not just active ones):

| Method | Aug 24 | Aug 31 | Sep 7 |
| --- | ---: | ---: | ---: |
| Predict zero | .08517 | .08144 | .08569 |
| 80% of last week's sales | .04987 | .03657 | .04267 |
| Weekly-origin LightGBM, lag and basket features | .04623 | .03442 | .03610 |
| CatBoost, rolling examples and matched normalization | .04104 | .03226 | .03564 |
| Compact quantile net with context and basket features | .03982 | .03204 | .03557 |
| Development blend with market and launch adjustments | .03848 | .03161 | .03533 |

The LightGBM pilot above was trained through Aug 3; CatBoost and the MLP were
trained through Aug 24. Repeating last week's revenue exactly scored .04722
on Sep 7. On the three dates, a comparable CatBoost without the matched
normalization averaged .03699 versus .03631 with it. I also tried GRU and
convolutional sequence encoders, and separate classifiers for the sales-count
tail. Neither gave a reliable enough gain to keep. The simpler networks and
trees performed well in combination. I used a 40% CatBoost / 40% MLP / 20%
LightGBM blend to balance performance on the transition into autumn and
on the official split, and averaged multiple seeds and sampling schedules.
The market adjustment helped particularly on Aug 24 but was not an improvement
on every date, so I shrank the volume correction.

With the final settings, `--validate` (seed 0, training labels through
Sep 7) gave **0.03520132 MAE** on the official validation table, versus
0.03528141 before the final adjustments. This was an end-to-end rerun from
the database and took 2,222 seconds (about 37 minutes) here. These are
validation results used for model selection, not test scores.
