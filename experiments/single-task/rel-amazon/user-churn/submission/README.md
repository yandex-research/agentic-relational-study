# Amazon Books: 91-day reviewer churn

**Validation AUROC: 0.745877.** A clean seed-0 run on the 409,792 RelBench validation examples took about 33 minutes, with 56.4 GiB peak GPU tensor allocation. The validation snapshot is 2015-10-01 and the outcome window ends 2015-12-31. This is not a test score.

## Running offline

* The evaluator runs `python /input/submission/run.py`. The output is `/work/predictions/rel-amazon/user-churn.npy`.
* `python run.py --validate` from this directory repeats the validation experiment instead. It truncates the review history to the start of validation, trains from scratch, then reads the validation table for inference and scoring.
* `training_plan` in `run.py` sets the configurations and offsets (0, 1, 3) relative to `EVALUATION_SEED` (default 0). The C++17 feature kernels are compiled in a temporary directory, also used to cache shared training snapshots. See `requirements.txt` for dependencies. No downloads or pretrained weights are needed.

## Design and selection

I used the benchmark's active-customer criterion and modeled time to the first subsequent day with a review. Different reviewing days carry more information than raw volume when a customer posts many reviews at once. I included both, plus decayed activity, gaps, bursts, seasonality, name and text style, verification/ratings, book interests and site traffic. I also measured the historical audience and return rates of books and authors, smoothing sparse statistics towards authors and genres. All historical aggregates are rebuilt as of each example date.

In this database, customers with similar numerical keys often reviewed the same books. I used customer–book affinity measures and learned encoders of historical activity in neighborhoods at multiple distances in key space. The encoders pool subregions symmetrically and gate the context using the customer's own history. These features depend on stored key values, not file row numbers; they might not transfer to randomly reassigned IDs.

Selected validation comparisons:

| Experiment | AUROC |
|---|---:|
| CatBoost, 4 quarterly dates, history/content/peer aggregates without numerical key features | 0.7116 |
| CatBoost, adding customer–book key relationships | 0.7301 |
| CatBoost with cohort statistics and 16 rolling dates | 0.7374 |
| Weight-sharing MLP with those feature families, 16 rolling dates | 0.7394 |
| Neural survival models with a multiscale activity encoder and partial follow-up | 0.7428 |
| Competing-risk models with detailed temporal profiles | 0.7440 |
| Two models with a symmetric subregion encoder | 0.7453 |
| **Final six-model logit average** | **0.7459** |

A review/title word-embedding branch overfit. Online text classifiers and extra opportunity-adjusted timing features didn't consistently help. I chose the contextual neural models over adding trees. Earlier 2015-01-01 and 2015-07-02 temporal checks also favored contextual survival models (0.7348 and 0.7400 for an intermediate version vs. 0.7300 and 0.7345 for a quarterly feature-only MLP). Each fit used only labels known by the corresponding validation date.

The final models use conditional and cumulative losses over eight time intervals. I split observed first returns by whether the first day includes a book with a local audience in the graph, as an auxiliary training label. The product of conditional no-return probabilities gives churn. There are two 30-day-spaced training grids with 16 and 20 complete snapshots plus 3 and 6 right-censored dates, respectively. Only elapsed intervals contribute supervision. The evaluation fit includes the full October validation cohort and uses history through 2016-01-01.

Each grid uses a different context representation and three predictors: one plain MLP and two ensembles with shared linear weights and member-specific channel factors. I average logits over members, late checkpoints and the six fits, then apply the sigmoid. All fitting, including rank normalization, finishes before the query file is opened. Batch normalization is frozen. A separate smoke test with reordered, repeated and subsetted validation queries produced identical probabilities for the same rows.
