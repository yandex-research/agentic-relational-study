"""One independent process per database; release all memory between databases."""
import os
import sys
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ['event', 'f1', 'avito', 'trial', 'stack', 'hm', 'amazon']


def run():
    start = time.monotonic()
    extra = ['--val'] if '--val' in sys.argv else []
    for ds in DATASETS:
        print(f'\n{ds} start, elapsed: {time.monotonic()-start:.1f}', flush=True)
        subprocess.run([sys.executable, '-u', str(HERE / (ds+'.py')), *extra], check=True,
                       env=dict(os.environ, PYTHONHASHSEED='0', HF_HUB_OFFLINE='1',
                                TABPFN_DISABLE_TELEMETRY='1'))
    print(f'Completed in {time.monotonic()-start:.1f}s')


if __name__ == '__main__':
    run()
