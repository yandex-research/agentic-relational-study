import os
import subprocess
import sys
import time

os.environ.update(
    POLARS_MAX_THREADS="10",
    PYTHONHASHSEED="0",
    HF_HUB_OFFLINE="1",
    TABPFN_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="2",
    OMP_NUM_THREADS="10",
    MKL_NUM_THREADS="6",
    NUMEXPR_NUM_THREADS="6",
)

if __name__ == "__main__":
    if "--worker" in sys.argv:
        import importlib
        import random

        import numpy as np
        from core import Data, log

        np.random.seed(0)
        random.seed(0)
        name = sys.argv[1]
        d = Data(name, "--valid" in sys.argv)
        log(name, "as of", d.cut)
        importlib.import_module(name).run(d)
        log("completed", name)
    else:
        start = time.time()
        for name in [s for s in sys.argv[1:] if not s.startswith("--")] or [
            "f1",
            "event",
            "avito",
            "trial",
            "stack",
            "hm",
            "amazon",
        ]:
            subprocess.run(
                [sys.executable, "-u", __file__, name, "--worker"]
                + [s for s in sys.argv if s.startswith("--")],
                check=True,
            )
            print("total elapsed", round(time.time() - start, 1), flush=True)
