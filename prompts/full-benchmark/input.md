# Files

- `/input/relbench/<dataset>/db/` contains the database through the test cutoff.
- `/input/relbench/<dataset>/tasks/<task>/` contains `train.parquet` and `val.parquet`. This is the complete list of tasks for this study.
- `RELBENCH_CACHE_DIR` points to `/input/relbench`. Use `download=False` with RelBench 2.1.2.
- `python` uses `/input/venv`. See `/input/packages.txt` for versions. TabPFN 3.5 and NVIDIA Kumo Tabular weights are cached under `/input/models`.
- `/input` is read-only. Work in `/work`.

# Submission

Put your entry point at `/work/submission/run.py`. Only the contents of `/work/submission` carry over to evaluation. Include any extra code or packages needed for offline use.

The evaluator runs `python /input/submission/run.py` once for all tasks in a fresh `/work` with `EVALUATION_SEED=0`. It provides the same environment and data, plus `/input/queries/<dataset>/<task>.parquet` with the masked queries.

Write `/work/predictions/<dataset>/<task>.npy` for each task. Use a one-dimensional numeric NumPy array in query order, with positive-class probabilities for classification and predicted values for regression. Exit when all files are written.
