"""Private host-side collection and scoring. Never import submission code here."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

setup = Path(__file__).resolve().parent
study = setup.parent
kit = study / "kits/models-v1/input"
reference = setup / "upstream/baseline_results/results.csv"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(path):
    if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected regular file {path}")


def safe(base, relative):
    path = base / relative
    if path.resolve(strict=True) != path or not path.is_relative_to(base):
        raise ValueError("Invalid path")
    return path


def run(name):
    if not re.fullmatch("pi-[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run")
    return safe(study / "runs", name)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def preflight(full=False):
    if (
        digest(reference)
        != "cd54bc8a852e4f57be70f687a3763b4d6a9b044bce5bdc90cd3e132d8e9e5047"
    ):
        raise RuntimeError("Changed public board")
    assert {p.name for p in kit.iterdir()} == {
        "venv",
        "models",
        "README.md",
        "packages.txt",
        "relbench",
    }
    assert (kit / "README.md").read_bytes() == (setup / "input.md").read_bytes()
    reports = [load(p) for p in sorted(setup.glob("rel-*.json"))]
    audit = load(setup / "audit.json")
    tasks = {k: v for r in reports for k, v in r["tasks"].items()}
    assert len(reports) == 7 and len(tasks) == 21 and tasks.keys() == audit.keys()
    checks = load(
        setup
        / "upstream/packages/relarena/src/relarena/checksums/relbench_v1_checksums.json"
    )
    assert {k: v["checks"] for k, v in tasks.items()} == checks
    assert all(
        not v["differences"]
        and max(v["constant-global"], v["constant-per-entity"]) < 1e-9
        for v in audit.values()
    )
    files = {k: v for r in reports for k, v in r["files"].items()}
    base = kit / "relbench"
    assert set(files) == {
        str(p.relative_to(base)) for p in base.rglob("*") if not p.is_dir()
    }
    for key, sha in files.items():
        p = safe(base, key)
        assert "/db/" in key or p.name in ("train.parquet", "val.parquet")
        if full:
            assert digest(p) == sha, key
    return {
        "tasks": len(tasks),
        "instructions": digest(setup / "input.md"),
        "controller": digest(setup / "control.py"),
        "board": digest(setup / "public-board.csv"),
        "databases": len(reports),
        "files": len(files),
        "freeGiB": shutil.disk_usage(study).free // 2**30,
    }


def snapshot(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in submission")
        if path.is_dir():
            continue
        validate(path)
        files[str(path.relative_to(folder))] = digest(path)
    if "run.py" not in files:
        raise ValueError("Missing run.py")
    return files


def freeze(name):
    base = run(name)
    assert load(base / "result.json")["phase"] == "development"
    if (base / "frozen.json").exists():
        return load(base / "frozen.json")["sha256"]
    src = safe(base, "work/submission")
    files = snapshot(src)
    temp = Path(tempfile.mkdtemp(dir=base)) / "submission"
    shutil.copytree(src, temp)
    assert snapshot(temp) == files
    temp.rename(base / "submission")
    temp.parent.rmdir()
    sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    save(base / "frozen.json", {"files": files, "sha256": sha})
    return sha


def linktree(src, dst):
    shutil.copytree(src, dst, symlinks=True, copy_function=os.link)


def stage(name):
    base = run(name)
    frozen = load(base / "frozen.json")
    if snapshot(base / "submission") != frozen["files"]:
        raise RuntimeError("Submission changed")
    target = Path(tempfile.mkdtemp(prefix="eval-", dir=study / "kits")) / "input"
    linktree(kit, target)
    linktree(base / "submission", target / "submission")
    paths = list((setup / "queries").glob("*/*.parquet"))
    assert len(paths) == 21
    for p in paths:
        query = target / "queries" / p.parent.name / p.name
        query.parent.mkdir(exist_ok=True, parents=True)
        os.link(p, query)
    save(target.parent / "source.json", {"name": name, "sha256": frozen["sha256"]})
    return str(target)


def prediction(base, key, n, binary):
    import numpy as np

    path = safe(base, "work/predictions/" + key + ".npy")
    validate(path)
    if path.stat().st_size > n * 16 + 16384:
        raise ValueError("Oversized file " + key)
    pred = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        not isinstance(pred, np.ndarray)
        or pred.shape != (n,)
        or pred.dtype.kind not in "iuf"
    ):
        raise ValueError("Wrong prediction shape or dtype " + key)
    pred = np.asarray(pred, dtype=float)
    if not np.isfinite(pred).all() or (binary and (pred.min() < 0 or pred.max() > 1)):
        raise ValueError("Invalid prediction values " + key)
    return pred


def score(name, worker):
    import numpy as np
    import pandas as pd
    from relarena.evaluation.leaderboard import compute_leaderboard
    from relarena_core.metrics import primary_metric
    from relbench.tasks import get_task

    base = run(name)
    frozen = load(base / "frozen.json")
    public = pd.read_csv(reference)
    assert (
        digest(reference)
        == "cd54bc8a852e4f57be70f687a3763b4d6a9b044bce5bdc90cd3e132d8e9e5047"
    )

    def board(data):
        np.random.seed(0)
        return compute_leaderboard(data, kinds=None).elo.sort_values(ascending=False)

    expected = pd.read_csv(setup / "public-board.csv").set_index("method").elo
    actual = board(public)
    # Two methods share 1792.6. A tie may reverse order across builds.
    pd.testing.assert_series_equal(
        actual.sort_index(), expected.sort_index(), check_exact=True, check_dtype=False
    )
    output = run(worker)
    status = load(output / "result.json")
    assert status["status"] == "completed" and status["phase"] == "evaluation"
    origin = load(Path(status["input"]).parent / "source.json")
    assert origin == {"name": name, "sha256": frozen["sha256"]}
    rows = []
    for key in sorted(load(setup / "audit.json")):
        ds, task = key.split("/")
        t = get_task(ds, task, download=False)
        labels = t.get_table("test", mask_input_cols=False)
        metric = primary_metric(t)
        pred = prediction(output, key, len(labels.df), metric.__name__ == "roc_auc")
        value = metric(labels.df[t.target_col].to_numpy(), pred)
        assert np.isfinite(value)
        rows.append(
            {
                "model": name,
                "kind": "system",
                "dataset": ds,
                "task": task,
                "seed": 0,
                "selected": True,
                "metric": metric.__name__,
                "test_score": float(value),
            }
        )
    assert len(rows) == 21
    ranking = board(pd.concat([public, pd.DataFrame(rows)], ignore_index=True))
    assert len(ranking) == 21
    summary = {
        "worker": worker,
        "rank": int(ranking.rank(ascending=False, method="min")[name]),
        "elo": float(ranking[name]),
        "margin": float(ranking[name] - ranking.drop(name).max()),
        "elapsedMs": status["elapsedMs"],
    }
    return {
        "name": name,
        "sha256": frozen["sha256"],
        "summary": summary,
        "tasks": rows,
        "board": ranking.to_dict(),
    }


def gpu():
    def rows(*args):
        return subprocess.check_output(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True
        ).splitlines()

    info = rows("--query-gpu=index,memory.total,uuid,memory.used,utilization.gpu")
    pids = rows("--query-compute-apps=gpu_uuid,pid")
    devices = []
    for row in info:
        i, total_mib, uid, used, util = row.split(", ")
        if int(total_mib) * 1024**2 < 80_000_000_000:
            continue
        jobs = [int(l.split(", ")[1]) for l in pids if l.startswith(uid + ", ")]
        devices.append(
            {
                "index": int(i),
                "uuid": uid,
                "used": int(used),
                "util": int(util),
                "jobs": jobs,
            }
        )
    return devices


if __name__ == "__main__":
    os.umask(0o077)
    op, *args = sys.argv[1:]
    if op == "check":
        out = preflight(args == ["full"])
    elif op == "freeze":
        out = freeze(*args)
    elif op == "stage":
        out = stage(*args)
    elif op == "score":
        out = score(*args)
    elif op == "gpu":
        out = gpu()
    else:
        raise ValueError("Invalid operation")
    print(json.dumps(out, allow_nan=False))
