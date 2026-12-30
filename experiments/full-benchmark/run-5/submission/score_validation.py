"""Check every validation array and reproduce the report's metric table."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

REGRESSION = {
    'item-ltv', 'user-ltv', 'ad-ctr', 'user-attendance', 'driver-position',
    'item-sales', 'post-votes', 'site-success', 'study-adverse',
}


def main():
    results = []
    for path in sorted(Path('/input/relbench').glob('rel-*/tasks/*/val.parquet')):
        dataset = path.parents[2].name
        task = path.parent.name
        target = pd.read_parquet(path).iloc[:, -1].to_numpy(dtype=float)
        output = Path('/work/validation') / dataset / (task + '.npy')
        p = np.load(output, allow_pickle=False)
        assert p.shape == target.shape and p.ndim == 1, output
        assert p.dtype.kind in 'fiu' and np.isfinite(p).all(), output
        assert p.min() >= 0, output
        if task not in REGRESSION or task in {'site-success', 'ad-ctr'}:
            assert p.max() <= 1, output
        if task in REGRESSION:
            metric, score = 'MAE', mean_absolute_error(target, p)
        else:
            metric, score = 'AUROC', roc_auc_score(target, p)
        results.append(f'| {dataset} | {task} | {metric} | {score:.6f} |')
    assert len(results) == 21, len(results)
    print('| Database | Task | Metric | Validation |')
    print('|---|---|---|---:|')
    print('\n'.join(results))


if __name__ == '__main__':
    main()
