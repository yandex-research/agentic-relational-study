"""Make one read-only input directory per task from the checked study kit."""

import ast
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

PYLIB = Path("venv/lib/python3.12/site-packages")
INFO = "relbench-2.1.2.dist-info"


def keep_registration(src, dst, kind, dataset, task):
    """Keep the original loader functions and just one registration."""
    module = dataset.removeprefix("rel-")
    text = (src / "__init__.py").read_text()
    program = ast.parse(text)
    args = [dataset, task] if kind == "tasks" else [dataset]
    calls = [
        x
        for x in program.body
        if isinstance(x, ast.Expr)
        and isinstance(x.value, ast.Call)
        and isinstance(x.value.func, ast.Name)
        and x.value.func.id == "register_" + kind[:-1]
    ]
    (match,) = [
        x
        for x in calls
        if [ast.literal_eval(arg) for arg in x.value.args[: len(args)]] == args
    ]
    (imp,) = [
        x
        for x in program.body
        if isinstance(x, ast.ImportFrom) and x.module == "relbench." + kind
    ]
    lines = text.splitlines(keepends=True)
    header = (
        "".join(lines[: imp.lineno - 1])
        + f"from relbench.{kind} import {module}\n"
        + "".join(lines[imp.end_lineno : calls[0].lineno - 1])
    )
    if kind == "datasets":
        # The original registry also loads two unrelated optional datasets lazily.
        start = header.index('    if name.startswith("ctu-")')
        end = header.index("    dataset = cls(", start)
        header = (
            header[:start]
            + "    cls, args, kwargs = dataset_registry[name]\n"
            + header[end:]
        )
    dst.mkdir()
    (dst / "__init__.py").write_text(
        header + ast.get_source_segment(text, match) + "\n"
    )
    hashes = json.loads((src / "hashes.json").read_text())
    key = f"{dataset}/tasks/{task}.zip" if kind == "tasks" else f"{dataset}/db.zip"
    (dst / "hashes.json").write_text(json.dumps({key: hashes[key]}) + "\n")
    filename = module + ".py"
    if kind == "datasets":
        os.link(src / filename, dst / filename)
        return
    cls = match.value.args[2]
    assert isinstance(cls, ast.Attribute) and cls.value.id == module
    source = (src / filename).read_text()
    nodes = ast.parse(source).body
    assert all(isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef)) for n in nodes)
    classes = [n for n in nodes if isinstance(n, ast.ClassDef)]
    (target,) = [n for n in classes if n.name == cls.attr]
    imports = "".join(source.splitlines(keepends=True)[: classes[0].lineno - 1])
    definition = ast.get_source_segment(source, target) + "\n"
    (dst / filename).write_text(imports + definition)
    return hashlib.sha256(definition.encode()).hexdigest()


def library(src, dst, key):
    """Preserve the exact assigned class, SQL, database code and shared API."""
    dataset, task = key.split("/")
    package = dst / "relbench"
    shutil.copytree(
        src / "relbench",
        package,
        symlinks=True,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("tasks", "datasets", "__pycache__", "*.pyc"),
    )
    for kind in ("datasets", "tasks"):
        digest = keep_registration(
            src / "relbench" / kind, package / kind, kind, dataset, task
        )
    # Drop project examples and listings of removed files from package metadata.
    shutil.copytree(
        src / INFO,
        dst / INFO,
        symlinks=True,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("METADATA", "RECORD"),
    )
    metadata = (src / INFO / "METADATA").read_text().split("\n\n", 1)[0]
    (dst / INFO / "METADATA").write_text(metadata + "\n\n")
    files = sorted(
        p.relative_to(dst).as_posix()
        for d in (package, dst / INFO)
        for p in d.rglob("*")
        if p.is_file()
    )
    (dst / INFO / "RECORD").write_text(
        "".join(f"{p},,\n" for p in files + [INFO + "/RECORD"])
    )
    return digest


def kit_path(c, key):
    return c.study / "kits" / ("single-v1-" + key.replace("/", "-")) / "input"


def verify(c, key, readme):
    kit = kit_path(c, key)
    assert kit.resolve(strict=True) == kit
    assert {p.name for p in kit.iterdir()} == {
        "README.md",
        "models",
        "packages.txt",
        "relbench",
        "venv",
    }
    assert (kit / "README.md").read_text() == readme
    assert (kit / "packages.txt").samefile(c.kit / "packages.txt")
    dataset, task = key.split("/")
    expected = {f"{dataset}/tasks/{task}/{split}.parquet" for split in ("train", "val")}
    expected |= {
        p.relative_to(c.kit / "relbench").as_posix()
        for p in (c.kit / "relbench" / dataset / "db").rglob("*")
        if p.is_file()
    }
    files = {
        p.relative_to(kit / "relbench").as_posix()
        for p in (kit / "relbench").rglob("*")
        if p.is_file()
    }
    assert files == expected
    assert all((kit / "relbench" / p).samefile(c.kit / "relbench" / p) for p in files)
    metadata = c.load(kit.parent / "scope.json")
    assert metadata["key"] == key
    assert metadata["files"] == package_files(c, kit)
    return {**{k: metadata[k] for k in ("key", "definition")}, "input": str(kit)}


def package_files(c, kit):
    return {
        str(p.relative_to(kit)): c.digest(p)
        for name in ("relbench", INFO)
        for p in (kit / PYLIB / name).rglob("*")
        if p.is_file()
    }


def build(c, key, readme):
    dest = kit_path(c, key)
    if dest.exists():
        return verify(c, key, readme)
    dataset, task = key.split("/")
    source = c.kit
    with tempfile.TemporaryDirectory(dir=dest.parent.parent) as tmp:
        pending = Path(tmp) / "pending"
        kit = pending / "input"
        kit.mkdir(parents=True)
        (kit / "README.md").write_text(readme)
        os.link(source / "packages.txt", kit / "packages.txt")
        c.linktree(source / "models", kit / "models")
        for path in [
            Path("relbench") / dataset / "db",
            Path("relbench") / dataset / "tasks" / task,
        ]:
            c.linktree(source / path, kit / path)
        shutil.copytree(
            source / "venv",
            kit / "venv",
            symlinks=True,
            copy_function=os.link,
            ignore=lambda folder, files: (
                ("relbench", INFO) if Path(folder) == source / PYLIB else ()
            ),
        )
        digest = library(source / PYLIB, kit / PYLIB, key)
        c.save(
            pending / "scope.json",
            {"key": key, "definition": digest, "files": package_files(c, kit)},
        )
        pending.rename(dest.parent)
    return verify(c, key, readme)


def prepare(c, key):
    """Build the same offline Pi input as in the original single-task session."""
    root = Path(__file__).resolve().parents[1]
    tasks = c.load(root / "experiments/single-task/tasks.json")
    assert set(tasks) == c.load(c.setup / "audit.json").keys() and key in tasks
    dataset, task = key.split("/")
    readme = (root / "prompts/single-task/input.md").read_text().format(
        dataset=dataset,
        task=task,
        module=dataset.removeprefix("rel-"),
        output="positive-class probabilities" if tasks[key] == "AUROC" else "regression predictions",
    )
    return Path(build(c, key, readme)["input"])


def stage(c, base, key):
    """Add the saved code and just the assigned task's masked queries."""
    frozen = c.load(base / "frozen.json")
    if c.snapshot(base / "submission") != frozen["files"]:
        raise RuntimeError("Submission changed")
    origin = prepare(c, key)
    folder = Path(tempfile.mkdtemp(prefix="single-eval-", dir=c.study / "kits"))
    kit = folder / "input"
    c.linktree(origin, kit)
    c.linktree(base / "submission", kit / "submission")
    query = kit / "queries" / (key + ".parquet")
    query.parent.mkdir(parents=True)
    os.link(c.setup / "queries" / (key + ".parquet"), query)
    c.save(folder / "source.json", {"name": base.name, "sha256": frozen["sha256"], "key": key})
    return str(kit)


def score(c, base, worker, key):
    """Read labels on the host after the offline worker exits."""
    import numpy as np
    import pandas as pd
    from relarena_core.metrics import primary_metric
    from relbench.tasks import get_task

    output = c.run(worker)
    status = c.load(output / "result.json")
    assert status["phase"] == "evaluation" and status["status"] == "completed"
    frozen = c.load(base / "frozen.json")
    origin = c.load(Path(status["input"]).parent / "source.json")
    assert origin == {"name": base.name, "sha256": frozen["sha256"], "key": key}
    dataset, task = key.split("/")
    obj = get_task(dataset, task, download=False)
    metric = primary_metric(obj)
    labels = obj.get_table("test", mask_input_cols=False).df[obj.target_col].to_numpy()
    binary = metric.__name__ == "roc_auc"
    pred = c.prediction(output, key, len(labels), binary)
    value = float(metric(labels, pred))
    assert np.isfinite(value)
    public = pd.read_csv(c.reference)
    selected = public[public.selected & (public.seed == 0) & (public.dataset == dataset) & (public.task == task)]
    assert len(selected) == selected.model.nunique() == 20
    sign = 1 if binary else -1
    return {
        "name": base.name,
        "sha256": frozen["sha256"],
        "summary": {
            "worker": worker,
            "task": key,
            "metric": metric.__name__,
            "test_score": value,
            "rank": 1 + int((sign * selected.test_score > sign * value).sum()),
            "elapsedMs": status["elapsedMs"],
        },
    }
