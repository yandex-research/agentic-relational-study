# Files

- `/input/relbench/{dataset}/db/` contains the database through the test cutoff.
- `/input/relbench/{dataset}/tasks/{task}/` contains `train.parquet` and `val.parquet`.
- `RELBENCH_CACHE_DIR` points to `/input/relbench`. Use `download=False` with RelBench 2.1.2. The task definition is in `/input/venv/lib/python3.12/site-packages/relbench/tasks/{module}.py`.
- `python` uses `/input/venv`. See `/input/packages.txt` for versions. TabPFN 3.5 and NVIDIA Kumo Tabular weights are cached under `/input/models`.
- `/input` is read-only. Work in `/work`.

# Submission

Put your entry point at `/work/submission/run.py`. Only the contents of `/work/submission` carry over to evaluation. Include any extra code or packages needed for offline use.

The evaluator runs `python /input/submission/run.py` in a fresh `/work` with `EVALUATION_SEED=0`. It provides the same environment and data, plus `/input/queries/{dataset}/{task}.parquet` with the masked queries.

Write `/work/predictions/{dataset}/{task}.npy` as a one-dimensional numeric NumPy array of {output} in query order. Exit when the file is written.
