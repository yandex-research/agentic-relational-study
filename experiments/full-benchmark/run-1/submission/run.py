"""RelBench v1. Run each dataset in its own process to bound memory."""
import os, sys, time, subprocess
from pathlib import Path

for k, n in [('OMP_NUM_THREADS', 10), ('OPENBLAS_NUM_THREADS', 4), ('MKL_NUM_THREADS', 6),
    ('NUMEXPR_NUM_THREADS', 8), ('POLARS_MAX_THREADS', 10)]:
    os.environ[k] = str(n)
os.environ['PYTHONHASHSEED'] = '0'
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

DATASETS = ['avito', 'event', 'f1', 'trial', 'stack', 'hm', 'amazon']


if __name__ == '__main__':
    start = time.time()
    for ds in (sys.argv[1:] or DATASETS):
        print('Starting', ds, time.ctime(), flush=True)
        subprocess.run([sys.executable, '-u', str(Path(__file__).with_name(ds + '.py'))], check=True)
        print(ds, 'done. Elapsed %.1fs' % (time.time() - start), flush=True)
