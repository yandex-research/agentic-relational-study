"""Per-thread activity sequences and auxiliary training targets."""
import numpy as np
import pandas as pd
from features import vote_signals
from timeline import HORIZON


def aux_labels(db, t, ids):
    # Use only complete days of the label period. Separate target for organic
    # exposure and for whether exposed threads get votes on the question.
    assert t + HORIZON <= db.until
    x = db.days
    s = x.between(t+1, t+HORIZON)
    u, _, quiet, *_ = vote_signals(x, s)
    f = {}
    for key, z in [('u', u), ('q', x.qu[s]>0), ('a', x.au[s]>0)]:
        y = db.cnt(x.q[s], quiet & z)[db.index[ids]]
        f['y_'+key] = y.astype('float32')
    return pd.DataFrame(f)


def sequence(db, t, ids, period=63, steps=24):
    """24 non-overlapping nine-week bins ending just before t."""
    sel = db.index[ids]
    local = np.full(db.n, -1, np.int32)
    local[sel] = np.arange(len(sel))
    n = len(ids)
    lo = t - steps*period

    def aggregate(x, cols):
        ss = x.between(lo, t)
        q = local[x.q[ss]]
        b = (x.d[ss]-lo)//period
        active = q >= 0
        key = q[active]*steps + b[active]
        for c in cols:
            vals = c[ss][active] if c is not None else None
            flat = np.bincount(key, vals, minlength=n*steps)
            yield flat.reshape(n, steps).astype('float32')

    x = db.days
    if not hasattr(db, 'seq_votes'):
        # Per-day quantities. These don't depend on the as-of date; cut
        # to each relevant period in aggregate() above.
        _, both, quiet, _, _, _, mix = vote_signals(x, slice(None))
        db.seq_votes = [quiet & (x.qu>0) & ~both, quiet & (x.au>0) & ~both,
                        quiet & both, quiet*x.qu, quiet*x.au,
                        (~quiet)*x.qu, (~quiet)*x.au, mix, (x.ad+x.qd)>0]

    age = t - db.qday[sel,None] - np.arange(steps-1,-1,-1)[None,:]*period
    # Distinguish no votes yet from the thread not existing yet.
    coverage = np.clip(age/period, 0, 1).astype('float32')
    log_age = np.log1p(np.maximum(age, 0)/period).astype('float32')
    seq = [coverage, log_age]
    seq.extend(aggregate(x, db.seq_votes))
    for stream in (db.answers, db.inc, db.cm):
        seq.extend(aggregate(stream, [None]))
    seq.extend(aggregate(db.h, [db.h.kind<=9]))
    for channel in seq[2:]:
        np.log1p(channel, out=channel)
    return np.stack(seq, axis=-1)
