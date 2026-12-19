# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest

import numpy as np
import trimesh as tr

from hybridfit.surface import Spec, Surface
from shell_sections import SectionFit, radial, sheet


def panel(origin, slope=0., rise=0.):
    x = np.array([0., 2., 2., 0.])
    p = np.column_stack([x+origin, [0.,0.,2.,2.], slope*x+rise])
    return Surface(Spec(p, .5*(p+np.roll(p,-1,axis=0))))


class TestShellSections(unittest.TestCase):
    def test_oriented_uneven_radii(self):
        mesh = tr.creation.annulus(.7,1.1,.28,sections=80)
        radii = np.linspace(.05, 1.4, 351)**1.2
        for scale in [.2,1.,4.]:
            m = mesh.copy().apply_scale(scale)
            mat = tr.transformations.rotation_matrix(.67, [1,3,5])
            m.apply_transform(mat)
            d = mat[:3,:3]
            for sign in [-1,1]:
                radius,_,_,vec = radial(m, np.zeros(3), d[:,0], sign*d[:,2],
                                        np.linspace(0,np.pi,33), radii*scale, scale, 0.)
                self.assertLess(abs(radius/scale-.7).max(), .005)
                np.testing.assert_allclose(vec[16],sign*d[:,1],atol=1e-8)

    def test_missing_and_clipped_do_not_count(self):
        m = tr.creation.box([2.,2.,.1])
        for z in [0.,1.]:
            radius,*_ = radial(m,[0.,0.,0.],[1.,0,0],[0.,0,1.],[.1,.2],[.1,.4,.7],2.,z)
            self.assertTrue(np.isnan(radius).all())

    def test_side_and_fixed_neighbor(self):
        a, b = panel(0.), panel(2.02,rise=.05)
        up = [0.,0.,1.]
        solver = SectionFit({'a':a,'b':b},{'a':up,'b':up},fixed=['b'])
        solver.join('a',1,'b',3,up,.01,.4)
        moves = solver.solve(.1)
        self.assertEqual(set(moves),{'a'})
        self.assertGreater(moves['a'][1,0],.015)
        self.assertAlmostEqual(moves['a'][1,2],.05,delta=.005)
        self.assertTrue(np.allclose(sheet(a,up)[0][:,:,2],.08))
        self.assertTrue(np.allclose(sheet(a,[0.,0.,-1.])[0][:,:,2],-.08))

    def test_straight_edges_and_slope(self):
        up = [0.,0.,1.]
        s = {'a':panel(0.),'b':panel(2.,slope=.1)}
        def evaluate(smooth):
            m = SectionFit(s,dict.fromkeys(s,up),fixed=['a'])
            m.join('a',1,'b',3,up,.01,smooth)
            move = m.solve(.25)['b']
            self.assertTrue(np.allclose(move[4:],(move[:4]+np.roll(move[:4],-1,axis=0))/2))
            return abs(.2+move[1,2]-move[0,2])
        self.assertLess(evaluate(1.), evaluate(0.)*.5)

    def test_reject_bad_frames(self):
        with self.assertRaises(ValueError):
            radial(None,[0,0,0],[0,0,1],[0,0,1],[0],[1,2],3.,1.)
        with self.assertRaises(ValueError):
            sheet(panel(0.),[1,0,0])
        with self.assertRaises(ValueError):
            SectionFit({},{}).solve(-1.)


if __name__ == '__main__':
    unittest.main()
