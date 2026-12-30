# Reproducing the experiments

Run the commands from the repository root. You only need [Pi](#pi) to develop new solutions.

## Environment setup

### Linux host

- Ubuntu 24.04 on x86-64 with unprivileged user namespaces
- Python 3.12.3 and the [headers](setup/headers.sha256) from `libpython3.12-dev` version `3.12.3-1ubuntu0.17`
- uv 0.14.0, Git, curl, g++ and libseccomp
- An idle NVIDIA GPU with 80 GB of memory for training, inference and new agent sessions

The [setup script](setup.sh) creates `~/agentic-relational-study` for the environment and run data. Clone the repository elsewhere, for example in `~/src/agentic-relational-study`. Setup stops if the data directory already exists.

### Data and checkpoints

Setup downloads the [databases](https://huggingface.co/datasets/stanford-star/relbench-v1/tree/7b1315473e42f10f7bb3f478bc501ca33e92ede7), [task labels](setup/labels.py) and [model checkpoints](setup/models.py).

To reuse local files, set any of these variables to absolute paths before running setup.

- `LABEL_CACHE` points to the root of the local RelBench cache, where labels are stored under `<dataset>/tasks/<task>/`.
- `MODEL_CACHE` points to the directory containing the [TabPFN and Kumo checkpoints](setup/models.sha256) under `tabpfn/` and `kumo/`.
- `PUBMED_SOURCE` points to the original [PubMedBERT checkpoint file](https://huggingface.co/NeuML/pubmedbert-base-embeddings).

Run on the Linux host.

```sh
bash environment/setup.sh
```

### Pi

Install Pi on a machine that can connect to the Linux host over SSH.

- Node.js 26.12.1
- Pi 1.10.0 with access to [GPT-6.3 Astra](study.json)
- An SSH alias named `gpu-host` for the Linux host

The [Pi adapter](isolation/pi.mjs) loads the SDK from `~/.pi/agent/install/releases/1.10.0`. For a fresh installation, copy [package.json](isolation/package.json) and [package-lock.json](isolation/package-lock.json) there and run `npm ci` in that directory.

Check the model settings from the repository root.

```sh
node environment/agent.mjs --check
```

## Recompute Elo

On the Linux host, run the [RelArena-α scorer](https://github.com/PriorLabs/relarena/tree/80788a220d846011a4e5e7f8e873673f4aea2b91) on the saved test scores. This uses the CPU and checks the ratings for both setups against the archived leaderboards.

```sh
python3 environment/replay.py
```

## Retrain and evaluate existing solutions

Run these commands on the Linux host. Replace `0` with the GPU index. Each evaluation runs offline with seed 0 and has 8 hours for preprocessing, training and inference. The evaluator prints the results directory.

### Full benchmark

Choose a saved run from `run-1` through `run-5`.

```sh
python3 environment/replay.py run-2 --gpu 0
```

### One task at a time

Replace `rel-event/user-repeat` with any [task ID](../experiments/single-task/tasks.json).

```sh
python3 environment/replay.py --task rel-event/user-repeat --gpu 0
```

## Run new experiments

Pi runs the agent’s commands on the Linux host over SSH. It saves the trace locally in `environment/traces/` and prints the remote workspace path. Keep the machine running Pi online until the session ends.

Use the GPU index on the Linux host in place of `0` and the last part of the workspace path in place of `pi-EXAMPLE`.

### Full benchmark

Start the session on the machine running Pi.

```sh
node --use-system-ca environment/agent.mjs astra gpu-host 0
```

Evaluate the solution on the Linux host.

```sh
python3 environment/replay.py --worker pi-EXAMPLE --gpu 0
```

### One task at a time

On the Linux host, prepare the data for one [task](../experiments/single-task/tasks.json).

```sh
python3 environment/replay.py --prepare-task rel-event/user-repeat
```

On the machine running Pi, start a session with the same task ID. The agent’s workspace has no internet access.

```sh
node --use-system-ca environment/agent.mjs astra gpu-host 0 rel-event/user-repeat
```

Evaluate the solution on the Linux host.

```sh
python3 environment/replay.py --task rel-event/user-repeat --worker pi-EXAMPLE --gpu 0
```
