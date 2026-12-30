# Results tables

See the [report](../REPORT.md) for a comparison of the two setups.

## Full benchmark

| File | One row per | Contents |
| :--- | :--- | :--- |
| [`runs.csv`](full-benchmark/runs.csv) | Run | RelArena-α rank out of 21, Elo, task wins, mean task rank by database, development time and evaluation time |
| [`models.csv`](full-benchmark/models.csv) | Model | Run count, first places and mean results |
| [`tasks.csv`](full-benchmark/tasks.csv) | Run and task | AUROC or MAE, task rank and best public score |
| [`task-means.csv`](full-benchmark/task-means.csv) | Model and task | Mean score and task rank |
| [`leaderboards.csv`](full-benchmark/leaderboards.csv) | Entry on each run’s leaderboard | All 21 entries, ranks and Elo ratings |

## One task at a time

| File | One row per | Contents |
| :--- | :--- | :--- |
| [`results.csv`](single-task/results.csv) | Task | Test score, rank, comparison with the 5 full runs, development time and evaluation time |
| [`leaderboard.csv`](single-task/leaderboard.csv) | Leaderboard entry | Rank and Elo with all 21 solutions combined into one entry |

A positive `single_gain` means higher AUROC or lower MAE than the mean of the 5 full runs. [`board.json`](single-task/board.json) stores the reference Elo ratings for the [scoring script](../environment/replay.py).

## Public results

- [`public-board.csv`](public-board.csv) gives each public entry’s rank and Elo before adding a submission.
- [`public-tasks.csv`](public-tasks.csv) contains the 420 selected seed-0 scores from [RelArena-α](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv).

## Columns

- `rank` in `runs.csv` is the submission’s place by Elo. In `tasks.csv` it is the submission’s place on that task. Higher AUROC and lower MAE are better.
- `margin` is the submission’s Elo minus the highest public Elo on the same board.
- `first` counts first-place finishes on RelArena-α. `wins` counts outright task wins.
- Database columns give mean task ranks. For example, `rel-amazon` averages 4 task ranks.
- `development_seconds` measures the agent’s work, including its own tests. `evaluation_seconds` measures the separate offline run from preprocessing through inference.
