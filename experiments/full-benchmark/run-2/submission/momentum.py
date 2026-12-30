"""Short-scale item volume & channel ratios. Computed rowwise."""

import numpy as np


def ratios(x, az=False):
    k = 25 if az else 22
    w = 4 if az else 6
    start = k + 11
    h = 91 if az else 7
    ref = 9 if az else 6
    dur = (
        [1, 3, 7, 14, 21, 30, 45, 60, 75, 91, 120, 150, 182, 273, 365, 547, 730]
        if az
        else [1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 21, 28, 35, 42, 56, 84, 140]
    )
    use = [0, 2, 3, 5, 7, 9, 10, 12, 14, 16] if az else [0, 1, 2, 4, 6, 8, 10, 11, 14, 15]
    more = []
    cnt = x[:, start + w * ref]
    frac = x[:, start + w * ref + 3].clip(0, 1)
    ages = x[:, k + 1].clip(0)
    if not az:
        rev = x[:, start + w * ref + 4] * 0.001

    def add(*a):
        more.extend(a)

    for i in use:
        dur_i = dur[i]
        if i == ref:
            continue
        pos = start + w * i
        vol = x[:, pos]
        share = x[:, pos + 3].clip(0, 1)
        days = x[:, pos + 1]
        add(
            np.log1p(vol / dur_i) - np.log1p(cnt / h),
            (vol + 0.75) / (cnt + 0.75),
            (vol + 1) / (np.minimum(dur_i, ages + 1) + 1.0),
            vol / np.maximum(days, 1),
            (share * vol + 0.75) / (frac * cnt + 0.75),
            ((1 - share) * vol + 0.75) / ((1 - frac) * cnt + 0.75),
        )
        if not az:
            price = x[:, pos + 5].clip(0)
            add(
                (price + 0.1) / (0.1 + x[:, start + w * ref + 5].clip(0)),
                (0.03 + x[:, pos + 4] * 0.001) / (0.03 + rev),
            )
    return np.column_stack(more).astype("f")
