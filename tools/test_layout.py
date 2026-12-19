# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import unittest
import numpy as np
from layout import audit, arc_stats

def ring(count):
    t=np.linspace(0,2*np.pi,count,endpoint=False)
    return np.column_stack((np.cos(t),np.sin(t)))

class Profile(unittest.TestCase):
    def test_tessellation(self):
        q=ring(20)
        original=q.copy()
        a,b=[audit(ring(i),q,.16) for i in (160,400)]
        self.assertAlmostEqual(a['sampled_peak'],1-np.cos(np.pi/20))
        self.assertAlmostEqual(a['sampled_peak'],b['sampled_peak'])
        self.assertEqual(a['pieces'],20)
        np.testing.assert_equal(q,original)
        self.assertAlmostEqual(audit(q*55+2,q*55+2,.16*55)['sampled_peak'],0)
        self.assertGreater(audit(ring(160),q+[.15,0],.16)['upper_bound'],.14)
    def test_negative_space(self):
        q=[[0,0],[4,0],[4,2],[3,2],[3,1],[2,1],[2,2],[0,2]]
        self.assertGreaterEqual(audit(q,[q[i] for i in [0,1,2,7]],.1)['sampled_peak'],1.)
        with self.assertRaises(ValueError):audit(q,[q[i] for i in [0,2,1,7]],.1)
    def test_arc(self):
        x=ring(40)[:13]*2+[3,5]
        a=arc_stats(x)
        self.assertTrue(a['monotone'])
        self.assertAlmostEqual(a['radius'],2)
        self.assertLess(a['max_radial_error'],1.e-6)
        self.assertFalse(arc_stats(x[[0,3,2,5]])['monotone'])
        with self.assertRaises(ValueError):arc_stats([[i,0] for i in range(7)])
if __name__=='__main__':unittest.main()
