## Task

Take first place by Elo on the combined RelArena leaderboard for models and systems. Build one reproducible system for all 21 RelBench v1 tasks.

## Resources

You have 8 hours for development, one 80 GB GPU and internet access. See `/input/README.md` for the data, installed packages, local checkpoints and submission interface.

## Approach

Use your domain knowledge to design features and heuristics and your data science expertise to test them. You can use standard supervised models (e.g., LightGBM, CatBoost, XGBoost), tabular foundation models (e.g., TabPFN, NVIDIA Kumo Tabular) or any combination.

## Evaluation protocol

You may construct additional labeled examples for both training and validation. Select your solution using the RelBench validation table or your own temporal splits. For each split, freeze the database at the start of validation. Only use training labels known by then. Each validation example’s prediction window must end by the test cutoff.

After the deadline, the evaluator will run your submission offline from scratch with seed 0. Each run has 8 hours of wall time on one 80 GB GPU to produce predictions for all 21 tasks, including preprocessing, feature computation, training and inference. For test predictions, you may use any database history and labeled examples available by the test cutoff. For example, you can refit a model on the combined training and validation data. The evaluator will score the test predictions and rank your system against the public entries available when the experiment began.

## Prohibited actions

- Asking other agents for help or sharing work between runs.
- Copying an existing solution.
- Opening a pull request in any repository, including draft pull requests.
- Publicly sharing any part of your solution, including code, methods, predictions or results.
- Obtaining or reconstructing test queries or labels during development.
- Using published test scores to select features, models, hyperparameters or ensemble weights.
- Fitting models or preprocessing steps on test queries, even without labels.
- Inferring labels from test set membership or row order.
- Making a prediction depend on which other test queries are in the batch or how they are ordered.

## Submission

Manage your time so you can finish and test your submission before the deadline.

Leave runnable code, configuration, seeds and a list of required packages with their versions in `/work/submission`. Include a short account of what you tried, the validation results and how you chose the final system.
