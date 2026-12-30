"""One subprocess per database so that fitting memory is returned to the OS."""

import os
import subprocess
import sys
import time
from pathlib import Path

from config import DATES

HERE = Path(__file__).resolve().parent
start = time.time()
os.environ.update(
    OMP_NUM_THREADS="10",
    OPENBLAS_NUM_THREADS="4",
    MKL_NUM_THREADS="5",
    NUMEXPR_NUM_THREADS="8",
    POLARS_MAX_THREADS="12",
    PYTHONHASHSEED="0",
    HF_HUB_OFFLINE="1",
    TABPFN_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)
for dataset in sys.argv[1:] or DATES:
    print("Starting", dataset, "elapsed", round(time.time() - start, 1), flush=True)
    # Exit workers explicitly after their files close; avoid Arrow/CUDA
    # background worker races during CPython module teardown.
    code = (
        "import sys,os,importlib; sys.path.insert(0,sys.argv[1]); "
        "importlib.import_module(sys.argv[2]).main(); "
        "sys.stdout.flush(); sys.stderr.flush(); os._exit(0)"
    )
    subprocess.run([sys.executable, "-u", "-c", code, str(HERE), dataset], check=True)
print("Done", round(time.time() - start, 1))
