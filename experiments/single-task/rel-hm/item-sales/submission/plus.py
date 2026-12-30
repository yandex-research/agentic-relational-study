"""Training label normalization. Never called on the inference snapshot."""
import numpy as np
from learn import to_np


def med(v, w):
    idx = np.argsort(v)
    i = np.searchsorted(np.cumsum(w[idx]), .5 * w.sum())
    return v[idx[i]] if w.sum() > 0 else np.nan


def neutral(x):
    # Training target variant: partially remove common shocks to a matched
    # set of items. No fitting on validation data or future inference batches.
    y = np.zeros(len(x), np.float32)
    t = to_np(x, 'dt')
    ix = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(t)]
    for i in (0, 1):
        c = f's{i}_'
        price = to_np(x, c + 'bfrac7')
        q = to_np(x, 'prior' + str(i))
        a = to_np(x, 'p' + str(i))
        n = to_np(x, c + 'q7')
        age = to_np(x, c + 'age')
        yy = to_np(x, 'ywk' + str(i))
        r = yy / (a + 1.)
        w = np.sqrt(a)
        valid = (price > .84) & (n >= 5) & (q > 5)
        factors = np.ones(len(x), np.float32)
        # Typical multiplicative deviations from the analytic prior for:
        # new, young high-volume, other high-volume, other.
        ref = [1.05, 1.02, 1.055, .966] if i else [1.01, 1.016, .972, .933]
        new = (age <= 7)
        young = ((age < 36) & ~new)
        high = q >= 30
        groups = np.select([new, young & high, high], [0, 1, 2], 3)
        for k, b in zip(ix[:-1], ix[1:]):
            sl = slice(k, b)
            if valid[sl].sum() < 50: continue
            v = valid[sl]
            vals = r[sl]
            wt = w[sl]
            for seg in range(4):
                g = (groups[sl] == seg)
                active = v & g
                if active.sum() < 30: continue
                z = med(vals[active], wt[active])
                target = ref[seg]
                factors[sl][g] = np.clip(target / (z + .001), .64, 1.45)
        y += yy * np.power(factors, np.where(price > .84, .82, .39))
    return y


