# rel-stack / post-votes

## Run

Use the supplied Python 3.12.12 CUDA environment (`requirements.txt` lists direct dependencies). No downloads, stored predictions or pretrained checkpoints are needed.

- Evaluation: `EVALUATION_SEED=0 python /input/submission/run.py`. Output: `/work/predictions/rel-stack/post-votes.npy`.
- Validation from source: `EVALUATION_SEED=0 python /work/submission/run.py --validate`. Optionally append `1` through `11` for earlier 91-day holdouts. These options read task labels for scoring only.

The settings, ensemble weights and default seed are in `run.py`; network and optimizer settings are in `model.py`. Each group uses four initializations from a seeded PyTorch random stream and averages log rates over four checkpoints per initialization. The full single-cutoff validation run takes about four minutes on the supplied machine.

## Method

The task implementation counts **question** upvotes in `(t, t + 91 days]`. About 95% of validation rows have no upvotes. For MAE, a small positive expected count does not justify a positive prediction: we want a conditional median. The model learns rates and makes the integer decision once, after averaging the rates. The first switch is at about 0.78 expected votes (mild overdispersion relative to Poisson), a little higher for young, bursty threads. Very sparse histories default to zero.

- `timeline.py` joins each question and its answers into a daily event stream. `features.py` estimates sustained attention separately from brief bursts following posting, edits, new answers, links, bounties or promotion. It discounts multiple same-day votes and accounts for the frequent pairing of question and answer votes. Exponentially weighted arrival rates at several time scales account for thread age. A mixture of the 240- and 600-day rates gives a starting rate for the learned models.
- `details.py` and `topics.py` add answer concentration and acceptance, incoming/outgoing link traffic, owner view-milestone badges, title/body structure, tag groups and historical interest in related topics. Text is from versions in `postHistory`, not the final edited posts. `sequence.py` builds 24 nine-week bins of activity and exposure.
- The network combines a tabular MLP with a GRU over the bins (also included a tabular-only variant). It predicts a multiplicative correction to the starting rate with a clipped-target Poisson loss. Auxiliary objectives predict future active voting days outside bursts, and the question/answer shares of those days. One variant also trains on the ranked probability score of a negative binomial distribution. Some models use calendar features directly; others use the past changes in overall vote rates to forecast a common multiplier (`forecast.py`).

## Splits and selection

I used 12 rolling validation starts, 2018-01-04 to 2020-10-01, spaced 91 days apart. For each, the database is frozen at the forecast origin and training includes only windows ending by then. Historical examples start in 2014, on the benchmark grid; two ensemble members also use origins every 13 days. Counts are constructed from historical votes, including additional examples from the database, without needing labels beyond the cutoff. The daily thread joins use completed days only, with the midnight question vote count at `t` included separately. The test refit uses history through 2021-01-01, including the completed validation window. Query rows are only used to look up predictions by PostId after inference.

| Method tried | Mean of 12 MAEs | RelBench validation MAE |
|---|---:|---:|
| Always zero | 0.077144 | 0.061690 |
| Decayed thread vote heuristic | 0.069541 | 0.057408 |
| Regularized log-linear rate correction | 0.068647 | 0.056281 |
| CatBoost Poisson with rate offset | 0.068463 | 0.056262 |
| Tabular MLP with rate offset | 0.068398 | 0.056249 |
| Compact GRU + tabular, auxiliary targets | 0.068302 | 0.055910 |
| GRU + tabular, calendar and ranked probability loss | 0.068270 | 0.055999 |
| **Submitted neural ensemble** | **0.068238** | **0.055987** |

I favored performance across periods over optimizing the last quarter alone. The gains among the better neural variants were small and changed with the quarter. I blended different feature sets, temporal adjustments and training grids, and chose the median threshold using rolling MAE and sensitivity to nearby thresholds. The final validation absolute error sum was 8,746 over 156,216 rows. These are development results, not test scores.
