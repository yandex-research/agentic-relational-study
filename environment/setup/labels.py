"""Source the four task directories needed by align.py. Run with a separate cache."""

import os
import shutil
import sys
from pathlib import Path

from relbench.tasks import download_task

cache = Path(os.environ["RELBENCH_CACHE_DIR"])
assert cache == Path(__file__).resolve().parent / "cached"
for dataset, task in (
    ("rel-amazon", "item-ltv"),
    ("rel-amazon", "user-ltv"),
    ("rel-hm", "item-sales"),
    ("rel-stack", "user-badge"),
):
    rel = Path(dataset) / "tasks" / task
    if len(sys.argv) == 1:
        download_task(dataset, task)
    else:
        (cache / rel).mkdir(exist_ok=True, parents=True)
        for split in ("train", "val", "test"):
            path = rel / (split + ".parquet")
            shutil.copyfile(Path(sys.argv[1]) / path, cache / path)
