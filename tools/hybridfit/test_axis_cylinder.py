# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
from .axis_cylinder import cylinder
from .codec import sample

class Axes(unittest.TestCase):
    def test_endpoints(self):
        for a,b in [([1,0,0],[2,0,0]),([0,.2,0],[0,-.3,0]),([-1,.2,.3],[-.98,.26,.42])]:
            sp=cylinder(a,b,.2,5.)
            m=sample(sp,5.)
            np.testing.assert_allclose(m.bounds.mean(0),np.mean([a,b],axis=0),atol=.001)
            self.assertTrue(m.is_volume)
    def test_invalid(self):
        with self.assertRaises(ValueError):cylinder([1,0,0],[1,0,0],.2,5)
