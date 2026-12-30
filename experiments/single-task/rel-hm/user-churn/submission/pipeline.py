"""Feature extraction, independent of the task/query tables."""
import time
import gc
import numpy as np
import polars as pl
from data import transactions, customers, articles, events, stats, hists, item_features, dynamic, wardrobe


START = time.monotonic()


def progress(*args):
    print(f'[{time.monotonic()-START:7.1f}s]', *args, flush=True)


def features(end):
    """Produce features for every purchase event through `end`.

    All historical aggregations are prefix-based. The first stage attaches
    direct customer/basket information to shopping days. We can then use
    attributes of past buyers when computing item features. The last two
    passes compute the re-order/exposure features, and how well the user's
    usual purchases match what is currently selling.
    """
    t = transactions(end)
    a = articles()
    c = customers()
    e = events(t)
    assert end < 400 and e['day'].max() == end
    assert t.columns == ['day','cid','aid','price','web']
    assert e.columns == ['cid','day','beg','qty']
    progress(len(t), 'transactions;', len(e), 'shopping days')
    s = stats(e,t,a,c)
    h = hists(e,s)
    progress('customer history')
    it, v = item_features(e,t,a,c,s,h)
    del c
    s = pl.concat([s,h,it],how='horizontal')
    del h,it
    progress('product history')
    dyn, r = dynamic(e,t,a,s,v)
    progress('exposure and repurchase features')
    w = wardrobe(e,t,a,s,v)
    s = pl.concat([s,dyn,w],how='horizontal')
    v = pl.concat([v,r],how='horizontal')
    gc.collect()
    progress('purchase and transaction features:', s.shape, v.shape)
    return e,t,a,s,v
