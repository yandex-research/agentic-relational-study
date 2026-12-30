"""Offline entry point. `python run.py --val [dataset ...]` runs a validation instead."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DATASETS = ["amazon", "hm", "stack", "avito", "event", "trial", "f1"]

if __name__ == "__main__":
    source = Path(__file__).resolve().parent
    os.chdir("/work")
    start = time.monotonic()
    env = os.environ.copy()
    env.update(
        POLARS_MAX_THREADS="12",
        MKL_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="4",
        OMP_NUM_THREADS="11",
        PYTHONHASHSEED="0",
        HF_HUB_OFFLINE="1",
        TABPFN_DISABLE_TELEMETRY="1",
    )
    val = "--val" in sys.argv
    tasks = [d for d in sys.argv[1:] if d in DATASETS] if val else []
    for ds in tasks or DATASETS:
        # Release memory and disk before processing the next database. Every
        # invocation starts with empty scratch space, including validation.
        with tempfile.TemporaryDirectory(prefix=ds + "-", dir="/work") as scratch:
            env["RELARENA_SCRATCH"] = scratch
            subprocess.run(
                [sys.executable, "-u", str(source / (ds + ".py"))] + (["--val"] if val else []),
                env=env,
                check=True,
            )
        print("Completed", ds, "in total %.1f seconds" % (time.monotonic() - start), flush=True)
