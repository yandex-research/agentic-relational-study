"""Review activity normalization.
Only historical reviews enter the traffic curves. A label scaling factor for
training can include traffic through the end of that training window. For
validation and inference we instead forecast traffic.
"""
import numpy as np

from data import reviews
from meta import metadata


def segments(m):
    return np.select([m.fiction>0, m.child>0, m.health>0, m.craft>0], [1, 2, 3, 4], 0).astype(np.int32)

class Traffic:
    def __init__(self, end):
        self.end = end
        meta, k = metadata()
        sg = segments(meta)
        self.sg = sg
        r = reviews(end)
        d = r['day'].to_numpy()
        p = r['p'].to_numpy()
        first = np.full(len(meta), 9999, np.int32)
        np.minimum.at(first, p, d)
        self.first = first
        a = d-first[p]
        # sales in mature products are a proxy for common changes in
        # reviewing activity, independent of the number of new releases.
        wt = np.minimum(1, .15+a/250)
        mature = np.bincount(d*5+sg[p], weights=wt, minlength=(end+1)*5).reshape(-1, 5)
        self.actual = mature
        self.total = np.bincount(d*5+sg[p], minlength=(end+1)*5).reshape(-1, 5)
        self.h = mature
        self.cum = np.cumsum(self.h, axis=0)
    def avg(self, t, k):
        return (self.cum[t]-self.cum[t-k])/k
    def future(self, t):
        assert t <= self.end
        return (.36*self.avg(t, 35)+.64*self.avg(t, 91))*.96
    def scale(self, t, train):
        assert t+91 <= self.end if train else t <= self.end
        y = self.avg(t+91, 91) if train else self.future(t)
        return y
    def offset(self, z, train):
        # Market multiplier with a historical denominator that depends on
        # product age and purchase frequency.
        ts, idx = np.unique(z['t'], return_inverse=True)
        ix = self.sg[z['pid']]
        def stack(f):
            return np.array([f(t) for t in ts], dtype=np.float32)[idx, ix]
        g = stack(lambda t:self.scale(t, train))
        v28 = stack(lambda t:self.avg(t, 28))
        v91 = stack(lambda t:self.avg(t, 91))
        v180 = stack(lambda t:self.avg(t, 180))
        v365 = stack(lambda t:self.avg(t, 365))
        n = z['c91'];a = z['age']
        quick = np.minimum(1, n/80)
        old = np.minimum(1, np.maximum(0, (a-90)/220))
        fast = (.42*v28+.58*v91)*quick+v91*(1-quick)
        slow = .35*v91+.45*v180+.2*v365
        w = old*(1-.85*quick)
        v = fast+(slow-fast)*w
        beta = (.65+.35*np.minimum(1, (z['age']+1)/91))*(.62+.38*np.minimum(1, z['c365']/22))
        return (np.log(g/v)*beta).astype(np.float32)
