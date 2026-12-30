"""Recompute the archived leaderboards or evaluate one unmodified submission."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HOST = Path.home() / "agentic-relational-study"
SETUP = HOST / "setup"
PYTHON = HOST / "kits/models-v1/input/venv/bin/python"
CONFIG = json.loads((HERE / "study.json").read_text())
FULL = REPO / "experiments/full-benchmark"
SINGLE = REPO / "experiments/single-task"
TASKS = json.loads((SINGLE / "tasks.json").read_text())


def use_kit():
    if not PYTHON.is_file():
        raise SystemExit(
            "Install the study environment first. See environment/README.md."
        )
    if Path(sys.executable) != PYTHON or os.environ.get("RELBENCH_CACHE_DIR") != str(
        SETUP / "original"
    ):
        paths = [
            "upstream/packages/relarena/src",
            "upstream/packages/relarena-core/src",
            "tabarena/packages/bencheval/src",
            "tabarena/packages/bencheval",
            "support",
        ]
        os.environ.update(
            PYTHONPATH=os.pathsep.join(str(SETUP / p) for p in paths),
            RELBENCH_CACHE_DIR=str(SETUP / "original"),
            PYTHONWARNINGS="ignore:Unknown solver options",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="2",
            PYTHONDONTWRITEBYTECODE="1",
        )
        os.execv(PYTHON, [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(SETUP))


def check_boards(reports):
    import control
    import numpy as np
    import pandas as pd
    from relarena.evaluation.leaderboard import compute_leaderboard

    public = pd.read_csv(control.reference)
    expected = pd.read_csv(control.setup / "public-board.csv").set_index("method").elo

    def check(frame, reference):
        np.random.seed(0)
        actual = compute_leaderboard(frame, kinds=None).elo
        pd.testing.assert_series_equal(
            actual.sort_index(),
            reference.sort_index(),
            check_exact=True,
            check_names=False,
            check_dtype=False,
        )

    check(public, expected)
    for name, report in reports:
        frame = pd.concat([public, pd.DataFrame(report["tasks"])], ignore_index=True)
        check(frame, pd.Series(report["board"]))
        print(name, "leaderboard matches", flush=True)

    single_board = REPO / "results/single-task/board.json"
    if single_board.is_file():
        tasks = [control.load(SINGLE / key / "evaluation.json")["task"] for key in TASKS]
        scores = pd.DataFrame(tasks).drop(columns=["rank", "worker", "elapsedMs"])
        expected = pd.Series(control.load(single_board)["board"])
        check(pd.concat([public, scores], ignore_index=True), expected)
        print("Single-task leaderboard matches", flush=True)


def worker(kit, gpu):
    """Use the original Linux supervisor locally, with the same input as the SSH bridge."""

    def read(name):
        return (HERE / "isolation" / name).read_text()

    source = (
        "import types,sys\nsys.modules['internet']=types.ModuleType('internet')\n"
        f"exec({read('internet.py')!r},vars(sys.modules['internet']))\n"
        "sys.modules['devproc']=types.ModuleType('devproc')\n"
        f"exec({read('devproc.py')!r},vars(sys.modules['devproc']))\n"
        + read("remote.py")
    )
    boot = (
        "import json,sys; config,source=json.loads(sys.stdin.buffer.readline()); "
        "exec(compile(source,'worker','exec')); start(config,source)"
    )
    config = {
        "phase": "evaluation",
        "limitMs": CONFIG["hoursPerEvaluationRun"] * 3600000,
        "test": False,
        "gpu": gpu,
        "input": kit,
        "argv": ["python", "/input/submission/run.py"],
        "seed": CONFIG["evaluationSeed"],
        "keepFixture": False,
    }
    with subprocess.Popen(
        ["/usr/bin/python3", "-I", "-S", "-c", boot],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        print(json.dumps([config, source]), file=proc.stdin, flush=True)
        info = proc.stdout.readline()
        if not info:
            raise RuntimeError("Worker startup failed. See the host error above.")
        folder = Path(json.loads(info)["base"])
        print(folder / "work/evaluation.log", flush=True)
        if not json.loads(proc.stdout.readline())["ready"]:
            raise RuntimeError("Sandbox unavailable")
        print("start", file=proc.stdin, flush=True)
        result = json.loads(proc.stdout.readline())
        if proc.wait() or result["status"] != "completed":
            raise RuntimeError(result)
    return folder.name


def evaluate(folder, gpu, fresh=False, task=None):
    import control
    import single_task

    if fresh:
        development = control.load(folder / "result.json")
        source = (
            single_task.prepare(control, task) if task else control.kit
        )
        if Path(development.get("input", control.kit)) != source:
            raise ValueError("The selected task does not match the Pi session.")
        expected = control.freeze(folder.name)
    else:
        record = control.load(folder / "evaluation.json")
        expected = record.get("source_sha256", record["sha256"])
    files = control.snapshot(folder / "submission")
    if (
        hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != expected
    ):
        raise ValueError(
            "Submission checksum mismatch. Check the PubMedBERT files and remove local caches."
        )
    if gpu not in {g["index"] for g in control.gpu()}:
        raise ValueError("Expected the index of a GPU with at least 80 GB of memory")
    base = Path(tempfile.mkdtemp(prefix="pi-", dir=HOST / "runs"))
    print("New evaluation directory", base, flush=True)
    shutil.copytree(folder / "submission", base / "submission")
    control.save(base / "frozen.json", {"files": files, "sha256": expected})
    if task:
        prediction_run = worker(single_task.stage(control, base, task), gpu)
        report = single_task.score(control, base, prediction_run, task)
    else:
        prediction_run = worker(control.stage(base.name), gpu)
        report = control.score(base.name, prediction_run)
    control.save(base / "evaluation.json", report)
    print(report["summary"])


if __name__ == "__main__":
    os.umask(0o077)
    reports = sorted(FULL.glob("*/evaluation.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", choices=[p.parent.name for p in reports])
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--worker", help="Server directory name of a fresh Pi session")
    parser.add_argument("--task", choices=TASKS, help="Evaluate one independent Astra task")
    parser.add_argument("--prepare-task", choices=TASKS, help="Build one task's input for Pi")
    args = parser.parse_args()
    if args.prepare_task and (args.run or args.worker or args.task or args.gpu is not None):
        parser.error("Use --prepare-task on its own.")
    if args.run and (args.worker or args.task):
        parser.error("Select a full run, a single task or a new worker.")
    if (args.gpu is not None) != bool(args.run or args.worker or args.task):
        parser.error("Specify a GPU with a run, task or worker.")
    if args.task and not args.worker and not (SINGLE / args.task / "evaluation.json").is_file():
        parser.error("No archived submission for this task.")
    use_kit()
    import control

    control.preflight()
    if args.prepare_task:
        import single_task

        print(single_task.prepare(control, args.prepare_task))
    elif args.worker:
        evaluate(control.run(args.worker), args.gpu, fresh=True, task=args.task)
    elif args.task:
        evaluate(SINGLE / args.task, args.gpu, task=args.task)
    elif args.run is None:
        check_boards((p.parent.name, control.load(p)) for p in reports)
    else:
        evaluate(FULL / args.run, args.gpu)
