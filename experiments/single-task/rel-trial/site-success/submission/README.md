# rel-trial/site-success

Run `EVALUATION_SEED=0 python /input/submission/run.py` in the supplied environment. It writes `/work/predictions/rel-trial/site-success.npy`. No network or previous run artifacts are needed. I used Python 3.12.12, the packages in `requirements.txt` and the provided `/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors`. Configuration is in the Python files. The seed defaults to 0; subsampling adds the year, the site simulation adds the facility ID, and CatBoost models use fixed offsets.

## Method

A single trial can affect hundreds of facilities. I therefore learn at **study level** and combine the forecasts at each site.

1. `data.py` reproduces the primary-analysis filters and requires all eligible p-values to be below .05. `history.py` builds Jan 1 risk sets from 2007 on, removing studies with prior results. Each training target covers the next 365 days and is known by the outer cutoff. Two CatBoost classifiers estimate the probability of reporting and the probability of an eligible primary analysis given reporting.
2. For success conditional on an eligible result, I average log odds from three TabPFN feature subsets on multi-site trials and use CatBoost for small trials. Features include design, enrollment, age vs treatment duration, geography, sponsor/condition histories, drug development activity, similar earlier trials and TF-IDF classifiers. Histories are frozen at each origin. Study-start fields (including baseline population) follow RelBench's declared timestamps.
3. I added clinical features and a fixed log-odds adjustment based on mechanism and endpoint. For example, a drug that lowers glucose need not reduce mortality. The hand-written drug/indication lexicons use approximate eras of clinical use, with dated evidence gated by forecast year. These are incomplete domain priors, not trial outcomes. The pandemic prior (faster reporting, vaccination vs hospitalized treatment) has little validation history.
4. `median.py` models each trial as absent, successful or unsuccessful. Given a defined rate, it computes masses at 0 and 1 analytically and estimates interior medians by simulation. Repeated links share a result but count multiple times. About 91% of validation targets were 0 or 1. The query file is used **only for lookup** after forecasting the database; no-candidate fallback is 0.

## Selection

`python run.py --validation-year 2020` uses the official validation table. Years 2013–19 use Jan 1 splits with the same 365-day window. Each run truncates the database before training. `python test_medians.py` checks exact enumeration on synthetic examples and the row-selection logic.

I selected on 2015–20 site MAE and checked trial log loss because annual MAE is noisy. Predicting zero averaged 0.4434. An early CatBoost event/success system with approximate medians averaged 0.3298 (0.3245 in 2020). TabPFN with multiple feature subsets worked better; adding Kumo Tabular did not improve it consistently. The clinical adjustment improved on the unadjusted TabPFN blend (about 0.306 mean MAE). Factoring reporting and eligibility improved event log loss.

| Forecast year | Site MAE |
| --- | ---: |
| 2015 | 0.2815 |
| 2016 | 0.3001 |
| 2017 | 0.2649 |
| 2018 | 0.3023 |
| 2019 | 0.2250 |
| 2020 (RelBench) | 0.2782 |
| **Mean of six years** | **0.2753** |

These are development scores. Two checks further back with less history were weaker: 2013 0.3792, 2014 0.4200. Trial mix shifts, studies starting inside the forecast window and correlated trials remain limitations. The default run refits using all annual windows through 2020 and history available on 2021-01-01.
