# rel-avito / ad-ctr

Run `python /input/submission/run.py` in the supplied environment (Python 3.12, `requirements.txt`, one CUDA GPU, local `/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors`). No fitted artifacts or network access are needed. `EVALUATION_SEED` defaults to 0; model settings and seed offsets are in `learners.py`, `network.py` and `denoise.py`.

The job scores every contextual ad in the database, **then** opens the masked queries for a keyed lookup and writes `/work/predictions/rel-avito/ad-ctr.npy`. `--dry-run` exercises everything except this last lookup. `--validate` freezes the database at May 8 and reports MAE against `val.parquet`. For other rolling tests use e.g. `--validate 9`; numbers are days since April 25.

## Method

* The task asks for CTR conditional on a click. For 1,149 of the 1,766 official validation ads there was just one click, so their CTR was the reciprocal of the future impression count. I estimated exposure separately from click propensity and targeted the median on a log scale.
* `data.py` generates overlapping daily four-day labels following the task's open-left, closed-right interval. The denominator counts non-null search IDs, including impressions without click flags. I verified the generated rows and CTRs against all 6,866 supplied examples. History features stop at each origin; only complete label windows by the fitting cutoff are used. For the May 14 refit the main learners use April 27 through May 10 origins inclusive, including validation. The auxiliary click model also uses April 26.
* The prior combines an inverse-volume term with a shrunk CTR. Volume is based on recency-weighted impression and user rates, ad age and overall traffic. I normalize completed training targets using realized market totals, substituting a forecast from frozen history at inference. From May 12, many user-days end with missing click indicators. I project these user-days and remaining traffic separately and adjust the category mix with partial pooling. This late-regime extrapolation is a heuristic not directly tested by the May 8 split.
* Features include gaps, trends, audience repetition, position, keyword vs. category traffic, locations, companion ads and historical CTR distributions. Two TF-IDF graphs using title, price and formatting aggregate similar ads' launch patterns and reach. I also used term frequencies in ordinary listings and past queries.
* To learn from ads with impressions but no clicks, I cross-fit a Poisson propensity model by ad. For **training labels only**, the realized impression characteristics inform a negative binomial distribution over click counts. I use positive counts with total weight equal to the estimated probability of at least one click. At scoring time the model sees only historical impression characteristics.
* The geometric blend uses neural distribution models (50%), CatBoost (28%) and TabPFN (22%). Most predict log corrections to the prior. Neural nets learn a histogram and point estimate with auxiliary tasks. CatBoost mixes Huber and squared-error fits. TabPFN uses both positive-click examples and training contexts sampled by the fractional weights.

## Selection

The training median scored 0.039864 on official validation; simple CatBoost on logged CTR and history features scored about 0.0290. The volume prior, title neighbours and non-clicked impressions helped. LightGBM, direct count prediction and title kernel ridge features did not clearly improve the blend.

I chose the blend over the single May 8 winner based on rolling backtests. A development blend gave about 0.0270 pooled MAE over origins 7, 9, 11, 13 and 15, versus about 0.0271–0.0273 for the individual families. Neural models had the strongest rolling performance and got the largest weight. The windows overlap, so the scores are not independent. Backtests of the submitted configuration:

| Origin | Prior | Neural | CatBoost | TabPFN | Ensemble |
|---|---:|---:|---:|---:|---:|
| May 4 | 0.027783 | 0.026122 | 0.026709 | 0.026302 | 0.026106 |
| May 8 (official) | 0.028955 | 0.027943 | 0.027587 | 0.027778 | 0.027681 |
| May 10 | 0.021194 | 0.020642 | 0.020505 | 0.020790 | 0.020449 |

Sparse history is the main limitation: the 284 validation ads with at most 20 prior impressions accounted for about 49% of the absolute error. A full May 14 dry run completed in about 8.3 minutes. I checked the order-preserving lookup and file serialization separately with synthetic IDs.
