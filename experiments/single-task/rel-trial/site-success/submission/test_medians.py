"""Small synthetic checks for the aggregation and output contract."""
import itertools
import unittest
import numpy as np
import pandas as pd

from median import site_forecast
from run import predict_rows


def enumerate_outcomes(h, p, weights):
    probabilities = np.array([1-h, h*(1-p), h*p]).T
    dist = {}
    for state in itertools.product(range(3), repeat=len(h)):
        state = np.array(state)
        n = weights[state>0].sum()
        if n:
            y = weights[state==2].sum()/n
            prob = probabilities[np.arange(len(state)),state].prod()
            dist[y] = dist.get(y,0.)+prob
    total = sum(dist.values())
    cum = 0.
    for y, mass in sorted(dist.items()):
        cum += mass/total
        if cum >= .5:
            return dist[0.]/total,dist[1.]/total,y


class TestSiteForecast(unittest.TestCase):
    def test_weighted(self):
        # A site with duplicate links, and a mix of almost certain and
        # quite uncertain reports. Check against exact enumeration.
        for w in [[1,1,1,1],[9,4,1,2],[5,1,3,2]]:
            h = np.array([.88,.8,.44,.28])
            p = np.array([.82,.25,.5,.7])
            links = pd.DataFrame({'facility_id':12,'nct_id':range(4),'cnt':w})
            proba = pd.DataFrame({'h':h,'p':p})
            est = site_forecast(links,proba,details=True,draws=50000)
            expected = enumerate_outcomes(h,p,np.array(w))
            np.testing.assert_allclose(est.loc[12,['p0','p1','yhat']],expected,atol=.01)

    def test_rows(self):
        links = pd.DataFrame({'facility_id':[5,8,7,7],'nct_id':[0,1,0,1],'cnt':[9,3,1,1]})
        proba = pd.DataFrame({'h':[.8,.8],'p':[.7,.3]})
        est = site_forecast(links,proba)
        q = pd.DataFrame({'facility_id':[7,3,5,8,7]})
        pred = predict_rows(est,q)
        np.testing.assert_array_equal(pred,[.5,0.,1.,0.,.5])
        np.testing.assert_array_equal(predict_rows(est,q.iloc[::-2]),pred[::-2])


if __name__ == '__main__':
    unittest.main()
