# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest

import numpy as np
from hybridfit.surface import Spec, Surface
from rim_register import project, register, refine
from shell_sections import SectionFit


def plate(x, y, h, z=0., slope=0.):
    p = np.array([[x,y,z], [x+1,y,z+slope], [x+1,y+h,z+slope], [x,y+h,z]])
    return Surface(Spec(p, (p+np.roll(p,-1,axis=0))/2))


class TestRegistration(unittest.TestCase):
    def fit(self, a, b):
        return SectionFit(dict(a=a,b=b),dict.fromkeys('ab',[0.,0.,1.]),fixed=['b'])

    def test_split_at_arbitrary_station(self):
        for start,h in ((0.,.33),(.33,1.67)):
            s = self.fit(plate(1.03,start,h,.04),plate(0.,0.,2.))
            m = register(s,('a',3),('b',1),.2,.01)
            np.testing.assert_allclose(m['station'][[0,-1]],[(start+h)/2,start/2],atol=1e-6)
            np.testing.assert_allclose(m['overlap'],-.03,atol=1e-6)
            np.testing.assert_allclose(abs(m['step']),.04,atol=1e-6)
            delta = s.solve(.2)
            self.assertEqual(list(delta),['a'])
            np.testing.assert_allclose(delta['a'][0],[-.04,0.,-.04],atol=.002)

    def test_measure_only_and_crease(self):
        s = self.fit(plate(.99,.12,1.,slope=.25),plate(0.,0.,2.))
        m = register(s,('a',3),('b',1),.2,.01,apply=False)
        self.assertTrue(m['valid'].all())
        np.testing.assert_allclose(m['degrees'],np.degrees(np.arctan(.25)),atol=1e-4)
        self.assertEqual(s.solve(.2),{})
        register(s,('a',3),('b',1),.2,.01,smooth=0.)
        self.assertAlmostEqual(s.solve(.2)['a'][1,2],0.)
        register(s,('a',3),('b',1),.2,.01,smooth=1.)
        self.assertLess(s.solve(.2)['a'][1,2],-.16)

    def test_miss_and_wrong_facing(self):
        for x,e in ((2.,3),(0.,1)):
            s = self.fit(plate(x,0.,1.),plate(0.,0.,2.))
            m = register(s,('a',e),('b',1),.2,.01,apply=False)
            self.assertFalse(m['valid'].any())
            with self.assertRaises(ValueError):
                register(s,('a',e),('b',1),.2,.01)

    def test_refine(self):
        p = refine(lambda t: [t[0]**2-4.,t[1]+.5], [1.,1.], .0001, iterations=12)
        np.testing.assert_allclose(p,[2.,-.5],atol=.0001)
        with self.assertRaises(ValueError):
            refine(lambda t: [np.nan], [0.], .01)

    def test_unequal_segments_and_bad_line(self):
        v,d = project([[.4,0.,0.],[1.,2.,.5]],[[0.,0.,0.],[1.,0.,0.],[1.,4.,0.]])
        np.testing.assert_allclose(v,[.2,.75])
        np.testing.assert_allclose(d,[0.,.5])
        with self.assertRaises(ValueError):
            project([[0.,0.,1.]],np.zeros((2,3)))


if __name__ == '__main__':
    unittest.main()
