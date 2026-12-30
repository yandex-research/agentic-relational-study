# rel-hm / user-churn

## Run

The evaluator should run `python /input/submission/run.py` with `EVALUATION_SEED=0`.
The script reads Parquet files directly and writes a 1-D array of **churn**
probabilities to `/work/predictions/rel-hm/user-churn.npy`. Nothing is downloaded.
`requirements.txt` lists package versions. The four C++17 feature kernels are
compiled with the environment's `g++` and OpenMP into `/work` at run time.

For the earlier official validation cutoff run `python run.py --validate`.
`--members 1` is an optional faster smoke test. All recipes, seed arithmetic
and ensemble weights are in `run.py`: 10 recipes, two seeds per recipe, seed
`EVALUATION_SEED + 1009*k` for member `k`. A separate fixed seed of 42 is
used for sampling training rows to estimate feature scales. As with other
CUDA training, small floating point variation is possible.

## Method

* A visit is a customer-day, with a basket of line items. Features include
  inter-visit times, exponentially decayed and channel-specific activity,
  price and discount patterns, demographics and membership, and product
  diversity. I also estimated typical prices, popularity, characteristics
  of previous buyers and the chance a product is ordered again. A customer's
  preferred categories can be compared to recent department sales trends.
  The event and item features are prefix computations. I checked this by
  recomputing them at July 20 and comparing to the same rows in the September
  7 run: all matched exactly.
* The model combines a set encoder for each basket, a causal GRU over visits
  and a direct connection from the latest visit. It predicts 13 discrete-time
  hazards of another visit, split by sales channel and reorder vs new purchase.
  Some members also learn which items in a basket get reordered. Most members
  further split ordinary purchases into segments such as clearance, high
  price or swimwear. The loss accounts for changing aggregate volumes by
  channel/segment. At prediction the segment mix is forecast from trailing
  transaction data. This helped especially across the end of summer sales.
* Labels are generated directly from successive visits. I checked the
  window logic against all 3,832,692 supplied training labels; all agreed.
  Each visit can supervise several weekly examples. The loss combines the likelihood
  of the next visit time and type with binary losses for fully observed weekly
  windows. Censoring masks out any unavailable outcomes. For a customer last
  seen `r` days ago, churn probability is the product of the daily no-visit
  probabilities for lags `r+1` through `r+7`, not from lag 1. I average the
  final four epochs of each seven-epoch fit and then average members.
* For test I train through September 14, including outcomes from the validation
  week. No query table is used to fit or transform anything. Inference scores
  the last known history of every observed customer in database order. Only
  after this does the script read the masked queries, for a customer ID lookup.

## Selection

I used eight weekly splits (Mondays July 20–September 7, 2020). For these
comparisons the models shared a training freeze of July 20 or earlier. Each
Monday's features and market forecast used history only through that Monday.
I computed AUROC separately on each split and averaged, so between-week
changes in the base rate do not affect the comparison.

| Development variant | Mean AUROC |
| --- | ---: |
| CatBoost on customer, visit, basket and frequency statistics | 0.7123 |
| Also product history, price comparisons and customer-product matches | 0.7138 |
| Also reorder rates and demand-adjusted frequency | 0.7144 |
| Feedforward time-to-next-visit model | 0.7157 |
| GRU with article encoder and channel-specific hazards | 0.7165 |
| Three GRU variants also separating reorders | 0.7177 |
| Four variants also modeling shifts in the assortment | 0.7186 |

I chose the recurrent survival ensemble. Adding CatBoost to a strong neural
blend gave essentially no improvement. I also tried attention, description
words, longer prediction horizons, and rolling residual calibration; gains
were small or inconsistent. I kept some variation in the demand assumptions
rather than relying on one forecast for the next week. CatBoost 1.2.10 was
used in development only.

With the training freeze advanced to **September 7, 2020**, I ran the final
20 members in two groups of 10 and averaged their churn probabilities. The
official validation AUROC on 76,556 customers was **0.72609** (individual
group averages 0.72609 and 0.72604). This is a validation result, not a
score on the hidden week. I also checked lookup with shuffled, repeated and
single rows, and checked a numeric `.npy` round trip.
