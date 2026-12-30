"""Private data checks. Run only on the host. Never expose labels to the agent."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from relarena.checksums.checksum import (
    CHECKSUMS_PATH,
    _canonical_label_order,
    table_checksum,
)
from relarena.dataset import drop_noncanonical_task_columns
from relbench.base import Table
from relbench.tasks import get_task

root = Path(__file__).resolve().parent
reference = json.loads(CHECKSUMS_PATH.read_text())
baseline = pd.read_csv(root / "upstream/baseline_results/results.csv")
audit = {}
for key, checks in reference.items():
    ds, name = key.split("/")
    t = get_task(ds, name, download=False)
    report = json.loads((root / (ds + ".json")).read_text())["tasks"][key]
    record = {"differences": report["differences"]}
    for split, field in [
        ("train", "inner_train"),
        ("val", "inner_eval"),
        ("test", "test_labels"),
    ]:
        table = drop_noncanonical_task_columns(
            t, t.get_table(split, mask_input_cols=False), ds
        )
        if split == "test":
            queries = pd.read_parquet(root / "queries" / ds / (name + ".parquet"))
            assert queries.equals(
                table.df[[t.time_col, t.entity_col]].reset_index(drop=True)
            ) or queries.equals(
                table.df[[t.entity_col, t.time_col]].reset_index(drop=True)
            ), key
        if field not in report["differences"]:
            continue
        other = root / "cached" / ds / "tasks" / name / (split + ".parquet")
        if not other.exists():
            raise ValueError(f"Missing comparison table {other}")
        c = Table.load(str(other))
        a = _canonical_label_order(table, t)
        b = _canonical_label_order(c, t)
        exact = int(table_checksum(b)) == checks[field]
        for col in (t.time_col, t.entity_col):
            assert (a.df[col].to_numpy() == b.df[col].to_numpy()).all(), key
        x, y = a.df[t.target_col].to_numpy(), b.df[t.target_col].to_numpy()
        delta = float(np.max(np.abs(x.astype(float) - y.astype(float))))
        record[split] = {"cachedMatches": exact, "maxAbs": delta}
        print(key, split, exact, delta, flush=True)
        assert np.allclose(x, y, atol=1e-8, rtol=1e-12)
    train = pd.concat(
        [t.get_table(s).df[[t.entity_col, t.target_col]] for s in ("train", "val")]
    )
    test = t.get_table("test", mask_input_cols=False).df
    y = train[t.target_col].astype(float)
    reg = report["metric"] == "mae"
    agg = "median" if reg else "mean"
    g = y.agg(agg)
    by_entity = (
        test[t.entity_col].map(y.groupby(train[t.entity_col]).agg(agg)).fillna(g)
    )
    for method, p in [
        ("constant-global", np.full(len(test), g)),
        ("constant-per-entity", by_entity.to_numpy()),
    ]:
        metric = next(m for m in t.metrics if m.__name__ == report["metric"])
        score = metric(test[t.target_col].to_numpy(), p)
        ref = baseline.loc[
            (baseline.model == method)
            & (baseline.dataset == ds)
            & (baseline.task == name)
            & baseline.selected
            & (baseline.seed == 0),
            "test_score",
        ].item()
        record[method] = abs(float(score - ref))
        assert record[method] < 1e-9, (key, method, score, ref)
    audit[key] = record
    print(key, "controls passed", flush=True)
(root / "audit.json").write_text(json.dumps(audit, indent=2))
print("Verified", len(audit), "tasks")
