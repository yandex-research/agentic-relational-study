# rel-amazon / user-ltv

## Running

- `python /input/submission/run.py` is the evaluator entry point. It expects the paths in `/input/README.md`, uses `EVALUATION_SEED` (default 0), and writes `/work/predictions/rel-amazon/user-ltv.npy`.
- `python submission/run.py --validate` from `/work` runs the same pipeline at 2015-10-01 with the supplied validation queries and reports MAE. `--smoke` uses only two training snapshots and one epoch, also on validation. No test queries are needed for either check.
- Uses the provided Python 3.12 environment (see `requirements.txt`), a CUDA GPU, and the system C++ compiler (tested with g++ 11.4.0, C++17 and OpenMP/libgomp). No downloads, model checkpoints, or previously generated files are needed. Build and scratch files are temporary, under `/work`. The two grids are processed in sequence to limit disk and GPU usage.

## Method

I made historical snapshots with the task's eligibility and label rules. For a reference day D, an eligible training customer has a review in (D−91, D]; the target is the total product price over **all** that customer's reviews in (D, D+91]. I kept duplicates. No learning snapshot ends its label window later than the split cutoff. One grid includes the recent official quarterly reference days plus three offsets; a second uses shifted dates, also including the newest fully labeled window. The final fit thus uses the available validation period. `preprocess.py` handles static attributes and per-record review features, and `tables.py` calls an OpenMP library built locally from `features.cpp`.

The main features are:

- Number of *different days* on which the customer reviews, plus review counts, spend, batch sizes, interarrival times, recency relative to usual intervals, trends, consistency, and exponentially weighted rates. I distinguish people who review regularly from people posting many reviews at once.
- Recent and long-term price distributions with outlier-resistant variants, genre and author diversity, product age and popularity, behavior of other reviewers of these books, and verified status. I use review and summary length and simple text indicators such as gifts, series, and advance copies.
- Graph and cohort features. Customer keys in this database have strong numerical clustering within book audiences. I use the key as a feature, measure proximity to historical co-readers, and pool historical graph statistics over neighborhoods at several key distances (`proximity.h`, `community.h`, `extra.h`, `bands.h`). This is dataset-specific, not something I'd expect to work with randomly reassigned keys. The convolution inputs are 12 scales of these pooled statistics on either side of the key, not sequences of query rows. All graph summaries are computed from the base database through D, **not** from the query table. `features.txt` is the final tabular feature subset. The query set is not used to fit transforms or models.

MAE calls for a median. I estimate survival curves (probabilities of exceeding dollar thresholds) with neural nets. There is a dedicated threshold at zero. For heavy reviewers the thresholds are scaled by a historical rate × price estimate, so similar relative spending changes can be learned across customers. The models combine a behavioral branch with graph statistics and convolutions over neighborhood scales. They differ in the fusion of branches and in the output: cumulative probabilities of a discrete distribution, individual threshold classifiers, or separate models for positive LTV and conditional size. I average **probabilities** before quantile extraction. The precise seeds, network choices and schedule are in `run.py`; `learner.py` contains the objectives and optimizer.

## Development and selection

On the supplied 2015-10-01 validation split, 64.2% of the targets were zero. Predicting zero had MAE **14.1407**. A CatBoost baseline on log(1 + LTV/6) with MAE and small predictions below $5 set to zero got **11.736**. I also tried CatBoost and LightGBM return classifiers to study which features helped; predicting just whether someone returns is not enough for this metric.

Some intermediate validation results (MAE, before quantile adjustments):

| Approach | 2015-10-01 |
|---|---:|
| Ordinal MLP, quarterly training rows, no customer key/cohort features | 11.540 |
| Same with customer key and initial co-reader features | 11.410 |
| MLP with more detailed cohort features | 11.335 |
| Two distributional nets, rolling examples and expanded graph features | 11.271 |
| Six-model ensemble with multiscale convolutions | 11.237 |

I retained the rolling examples, multiple parameterizations and the convolutions based on forward validation. Rescaling the threshold grid for high-volume reviewers helped more than a separate high-activity expert. I tried a GRU over daily review histories and supervised embeddings of hashed review tokens; neither beat the tabular/cohort models. The tokens in particular overfit quickly, so the final text features are simple cues.

I compared the estimated median with nearby quantiles, looking at late forward splits as well as October. Recent forecasts often overstated the probability of positive LTV; the error varied with review length and intensity, particularly around the new year. I chose a modest downward quantile adjustment (less for active or long-form reviewers) rather than optimizing it just for October. See `predict_amount` for the fixed rule. Approximate forward MAEs for the selected ensemble, using only training outcomes available at each prediction date:

| Date | Always zero | Raw median | Adjusted |
|---|---:|---:|---:|
| 2015-01-01 | 17.048 | 13.845 | 13.803 |
| 2015-07-02 | 16.549 | 13.293 | 13.279 |
| 2015-10-01 | 14.141 | 11.237 | 11.187 |

These are development results, not estimates from the masked test set. As checks I compared regenerated labels with the supplied training labels on two dates (agreement to cents), and verified on a sample that physically truncating the review table and changing the batch order/duplicates did not change the features.

A clean `EVALUATION_SEED=0 python submission/run.py --validate` run (including table reads, feature generation, six fits and inference) took 1,247 seconds on the provided machine and gave **11.187230 MAE**. The test run adds the most recent training windows to the two grids; the official masked queries and test labels were not used during development.
