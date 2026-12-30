"""Use cached RelBench 2.1.2 labels only if their full content matches upstream."""

import hashlib
import json
import shutil
from pathlib import Path

from relarena.checksums.checksum import (
    CHECKSUMS_PATH,
    _canonical_label_order,
    table_checksum,
)
from relbench.base import Table
from relbench.tasks import get_task

root = Path(__file__).resolve().parent
reference = json.loads(CHECKSUMS_PATH.read_text())
dev = root.parent / "kits/models-v1/input/relbench"


def checksum(table, t):
    return int(table_checksum(_canonical_label_order(table, t)))


for key, checks in reference.items():
    ds, name = key.split("/")
    file = root / (ds + ".json")
    report = json.loads(file.read_text())
    row = report["tasks"][key]
    if not row["differences"]:
        continue
    t = get_task(ds, name, download=False)
    for split, fields in [
        ("train", ["inner_train", "outer_train"]),
        ("val", ["inner_eval", "outer_val"]),
        ("test", ["test_labels"]),
    ]:
        if fields[0] not in row["differences"]:
            continue
        rel = Path(ds) / "tasks" / name / (split + ".parquet")
        source = root / "cached" / rel
        table = Table.load(str(source))
        target = root / "original" / rel
        if key == "rel-stack/user-badge":
            original = table.df[t.time_col]
            for unit in ["us", "ns", "ms", "s"]:
                values = original.astype("datetime64[" + unit + "]")
                if not (original == values).all():
                    continue
                table.df[t.time_col] = values
                if checksum(table, t) == checks[fields[0]]:
                    break
            print("Timestamp dtype", table.df[t.time_col].dtype, flush=True)
        if checksum(table, t) != checks[fields[0]]:
            print("Unresolved", key, split, flush=True)
            continue
        temp = target.with_suffix(".canonical.parquet")
        table.save(str(temp))
        table = Table.load(str(temp))
        assert checksum(table, t) == checks[fields[0]]
        temp.replace(target)
        if split == "test":
            masked = t._mask_input_cols(table)
            assert checksum(masked, t) == checks["outer_eval"]
            fields.append("outer_eval")
            masked.df.to_parquet(
                root / "queries" / ds / (name + ".parquet"), index=False
            )
        else:
            shutil.copyfile(target, dev / rel)
            with target.open("rb") as f:
                report["files"][str(rel)] = hashlib.file_digest(f, "sha256").hexdigest()
        for field in fields:
            row["checks"][field] = checksum(
                masked if field == "outer_eval" else table, t
            )
            assert row["checks"][field] == checks[field]
        row["differences"] = [f for f, v in row["checks"].items() if v != checks[f]]
        print("Matched", key, split, flush=True)
        file.write_text(json.dumps(report, indent=2))
