# Solving a relational learning benchmark with an AI agent

We wanted to see how well an AI agent could solve a relational learning benchmark given the freedom to choose its own approach. We tested the [Pi](https://github.com/earendil-works/pi) coding agent with GPT-6.3 Astra on [RelBench](https://github.com/stanford-star/relbench) v1 using [RelArena-α](https://github.com/PriorLabs/relarena)’s evaluation protocol. The benchmark covers 21 prediction tasks across 7 relational databases.

In our [blog post](https://research.yandex.com/blog/agentic-relational-study), we discuss what the agent’s solutions taught us about the data and how we could build better models. We also show how the agent exploited flaws in the benchmark and what that means for its scores.

## Experiments and results

We set reasoning to `max` and gave the agent one 80 GB GPU and up to 8 hours per session.

**Full benchmark.** We asked the agent to [take first place on RelArena-α](prompts/full-benchmark/agent.md) with one solution for all 21 tasks. We ran 5 independent sessions, each with access to the internet and the leaderboard.

**One task at a time.** In each of 21 independent sessions, we gave the agent a single task and its database. We asked it to [design features and choose a model](prompts/single-task/agent.md) without access to the internet or the leaderboard. We combined the 21 solutions into a single submission.

We scored each submission separately against the [same 20 public entries](results/public-board.csv). **The AI agent took 1st place on RelArena-α in both setups.**

| Setup | Average development time per task | Elo |
| :--- | :--- | ---: |
| [Full benchmark](REPORT.md#leaderboard) | 11 min | 2240 (mean of 5 runs) |
| [One task at a time](REPORT.md#results-by-task) | 76 min | 2480 |

The [report](REPORT.md) compares results by database and task and links to the code and Pi trace for each run.

## Repository layout

- [`experiments/`](experiments/) contains Pi traces, the agent’s code and evaluation results for both setups.
  - [**Full benchmark**](experiments/full-benchmark/) — `experiments/full-benchmark/run-<number>/`
  - [**One task at a time**](experiments/single-task/) — `experiments/single-task/<dataset>/<task>/`
- [`prompts/`](prompts/) contains the prompts and input instructions for the [full benchmark](prompts/full-benchmark/) and [individual tasks](prompts/single-task/).
- [`results/`](results/README.md) contains task scores and leaderboards for the [full benchmark](results/full-benchmark/) and [individual tasks](results/single-task/).
- [`environment/`](environment/README.md) contains dependency versions and scripts to set up the sandbox, run Pi sessions and evaluate submissions.

Each session directory has the same layout.

| Path | Contents |
| :--- | :--- |
| `events.jsonl` | Pi messages, tool calls and outputs, token usage and retries |
| `timeline.tsv` | Event times, durations and a short description of each action |
| `submission/` | The agent’s code, README, configuration and supporting files |
| `evaluation.json` | Test scores and timings for the run |

For each full run, `evaluation.json` also includes the RelArena-α leaderboard. The [single-task leaderboard](results/single-task/leaderboard.csv) combines the results of all 21 sessions.

We anonymized workspace paths, hostnames and hardware details. We also replaced run IDs and tool call IDs with sequential numbers and removed cost estimates from the Pi traces. The agent’s code is unchanged.

## Reproduce the experiments

- [Recompute Elo for both setups](environment/README.md#recompute-elo) from the saved task scores using the original RelArena-α scorer.
- Retrain and score a saved solution for the [full benchmark](environment/README.md#full-benchmark) or [a single task](environment/README.md#one-task-at-a-time) on an 80 GB GPU.
- Start a new Pi session to solve the [full benchmark](environment/README.md#full-benchmark-1) or [a single task](environment/README.md#one-task-at-a-time-1).

## Citation

If you use the code, traces or results in your research, please cite our blog post.

```bibtex
@misc{bazhenov2026agentic,
  author = {Bazhenov, Gleb and Rubachev, Ivan and Prokhorenkova, Liudmila},
  title = {We asked {AI} agents to solve a relational benchmark, here's what we've learned},
  year = {2026},
  howpublished = {Yandex Research Blog},
  url = {https://research.yandex.com/blog/agentic-relational-study}
}
```

## License

We release our contributions under the [Apache License 2.0](LICENSE). Third-party materials retain their original licenses.
