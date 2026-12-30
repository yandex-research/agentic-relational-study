# RelArena-α results

## Leaderboard

We scored each submission separately against the [same 20 public entries](results/public-board.csv). The agent ranked first by Elo each time, followed by TabPFN-Rel.

| Submission | Elo | Tasks won out of 21 |
| :--- | ---: | ---: |
| [Full run 1](experiments/full-benchmark/run-1/) | 2201 | 13 |
| [Full run 2](experiments/full-benchmark/run-2/) | 2254 | 14 |
| [Full run 3](experiments/full-benchmark/run-3/) | 2315 | 14 |
| [Full run 4](experiments/full-benchmark/run-4/) | 2200 | 13 |
| [Full run 5](experiments/full-benchmark/run-5/) | 2233 | 13 |
| **Mean of 5 full runs** | **2240** | **13.4** |
| [One task at a time](results/single-task/leaderboard.csv) | 2480 | 16 |

The single-task solutions beat the average score of the 5 full runs on **18 of 21 tasks**. On **13 tasks**, they beat all 5 full runs.

We ran each single-task experiment once. The [two setups](README.md#experiments-and-results) differed in the goal, the information available to the agent and the time it could spend on each task. We cannot attribute the difference in scores to the prompt alone. Our [blog post](https://research.yandex.com/blog/agentic-relational-study) discusses how data leakage and prior knowledge may have affected the scores.

## Results by database

For each task, we ranked the agent and the 20 public entries by test score. Each cell shows the mean rank across tasks in one database. A mean rank of 1 means the agent won every task in that database.

| Database | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean of 5 | Single task |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rel-amazon` | 1.75 | 1.00 | 1.75 | 1.50 | 1.25 | 1.45 | 1.00 |
| `rel-avito` | 4.00 | 2.00 | 2.33 | 3.33 | 3.67 | 3.07 | 1.33 |
| `rel-event` | 7.33 | 6.33 | 2.33 | 5.67 | 6.67 | 5.67 | 2.33 |
| `rel-f1` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `rel-hm` | 1.00 | 1.50 | 1.00 | 1.00 | 1.00 | 1.10 | 1.00 |
| `rel-stack` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `rel-trial` | 3.67 | 4.33 | 4.67 | 6.33 | 3.33 | 4.47 | 2.33 |

The agent won all 6 tasks in `rel-f1` and `rel-stack` in both setups. Its rank on `rel-event/user-attendance` ranged from 1st to 16th across the 5 full runs.

## Results by task

<details>
<summary>Compare test scores on all 21 tasks</summary>

Higher AUROC and lower MAE are better. The mean and best scores come from the 5 full runs. Rank and development time refer to the single-task solution. Each task links to its code and Pi trace.

| Task | Metric | Mean of 5 | Best of 5 | Single task | Rank out of 21 | Minutes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [`rel-amazon/item-churn`](experiments/single-task/rel-amazon/item-churn/) | AUROC | 0.83523 | 0.83851 | 0.84197 | 1 | 94 |
| [`rel-amazon/item-ltv`](experiments/single-task/rel-amazon/item-ltv/) | MAE | 38.337 | 35.852 | 34.124 | 1 | 98 |
| [`rel-amazon/user-churn`](experiments/single-task/rel-amazon/user-churn/) | AUROC | 0.73550 | 0.74201 | 0.72766 | 1 | 147 |
| [`rel-amazon/user-ltv`](experiments/single-task/rel-amazon/user-ltv/) | MAE | 13.526 | 13.450 | 13.269 | 1 | 91 |
| [`rel-avito/ad-ctr`](experiments/single-task/rel-avito/ad-ctr/) | MAE | 0.03133 | 0.03121 | 0.03026 | 1 | 56 |
| [`rel-avito/user-clicks`](experiments/single-task/rel-avito/user-clicks/) | AUROC | 0.69396 | 0.69960 | 0.69523 | 2 | 73 |
| [`rel-avito/user-visits`](experiments/single-task/rel-avito/user-visits/) | AUROC | 0.68047 | 0.68142 | 0.68558 | 1 | 67 |
| [`rel-event/user-attendance`](experiments/single-task/rel-event/user-attendance/) | MAE | 0.24147 | 0.23340 | 0.23647 | 3 | 60 |
| [`rel-event/user-ignore`](experiments/single-task/rel-event/user-ignore/) | AUROC | 0.84395 | 0.87324 | 0.87817 | 3 | 61 |
| [`rel-event/user-repeat`](experiments/single-task/rel-event/user-repeat/) | AUROC | 0.80406 | 0.82126 | 0.82801 | 1 | 48 |
| [`rel-f1/driver-dnf`](experiments/single-task/rel-f1/driver-dnf/) | AUROC | 0.82813 | 0.83490 | 0.83444 | 1 | 46 |
| [`rel-f1/driver-position`](experiments/single-task/rel-f1/driver-position/) | MAE | 3.026 | 2.868 | 2.958 | 1 | 37 |
| [`rel-f1/driver-top3`](experiments/single-task/rel-f1/driver-top3/) | AUROC | 0.91762 | 0.94004 | 0.94418 | 1 | 35 |
| [`rel-hm/item-sales`](experiments/single-task/rel-hm/item-sales/) | MAE | 0.02930 | 0.02891 | 0.02952 | 1 | 99 |
| [`rel-hm/user-churn`](experiments/single-task/rel-hm/user-churn/) | AUROC | 0.71659 | 0.71770 | 0.72165 | 1 | 81 |
| [`rel-stack/post-votes`](experiments/single-task/rel-stack/post-votes/) | MAE | 0.06190 | 0.06176 | 0.06171 | 1 | 55 |
| [`rel-stack/user-badge`](experiments/single-task/rel-stack/user-badge/) | AUROC | 0.89896 | 0.90012 | 0.90657 | 1 | 74 |
| [`rel-stack/user-engagement`](experiments/single-task/rel-stack/user-engagement/) | AUROC | 0.91283 | 0.91351 | 0.91563 | 1 | 90 |
| [`rel-trial/site-success`](experiments/single-task/rel-trial/site-success/) | MAE | 0.35982 | 0.32866 | 0.36093 | 4 | 63 |
| [`rel-trial/study-adverse`](experiments/single-task/rel-trial/study-adverse/) | MAE | 31.135 | 28.762 | 29.800 | 2 | 131 |
| [`rel-trial/study-outcome`](experiments/single-task/rel-trial/study-outcome/) | AUROC | 0.76139 | 0.76813 | 0.77948 | 1 | 90 |

</details>

The [full-run scores](results/full-benchmark/tasks.csv) and [single-task scores](results/single-task/results.csv) include the best public score for each task.
