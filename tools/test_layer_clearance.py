# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr

from layer_clearance import envelope, relief, leading_edge


class TestClearance(unittest.TestCase):
    def test_layers_and_misses(self):
        for scale in [.2,1.,5.]:
            for lift in [.45,.65]:
                mat = tr.transformations.rotation_matrix(.72,[2.,-3.,1.])
                mat[:3,3] = [1.,-.3,.8]
                base = tr.creation.box(np.full(3,scale)).apply_transform(mat)
                top = tr.creation.box(np.array([.6,.6,.2])*scale)
                top.apply_translation([0,0,lift*scale]).apply_transform(mat)
                p = tr.transformations.transform_points(np.array([[0,0,0],[.4,0,0]])*scale,mat)
                m = relief(base,top,p,mat[:3,2],scale)
                self.assertEqual(m['valid'].tolist(),[True,False])
                self.assertTrue(np.isnan(m['rise'][1]))
                self.assertAlmostEqual(m['clearance'][0],(lift-.6)*scale,places=5)
                self.assertAlmostEqual(m['rise'][0],(lift-.4)*scale,places=5)

    def test_lip_sampling(self):
        m = tr.creation.box([1.,2.,.3])
        data = leading_edge(m,[[0.,-2.,0.],[0.,0.,0.],[1.,-2.,0.]],
                            [0,1,0],[0,0,1],[.1,.7,.99,1.01,1.5],2.)
        np.testing.assert_array_equal(data['valid'],[True,False,False])
        np.testing.assert_allclose(data['station'],[1.,np.nan,np.nan])
        self.assertAlmostEqual(data['lower'][0],-.15)
        self.assertAlmostEqual(data['upper'][0],.15)

    def test_seat_keeps_exterior(self):
        from layer_clearance import reseat
        from hybridfit.surface import Spec
        p = np.array([[0.,0,0],[2.,0,0],[2.,1,0],[0.,1,0]])
        s = Spec(p, (p+np.roll(p,-1,axis=0))/2,scale=(.01,)*3,thickness=10.)
        for sign in [-1,1]:
            candidate,error = reseat(s,[0,0,sign],.6)
            np.testing.assert_allclose(candidate.nodes[:,2],sign*.04,atol=.000001)
            self.assertLess(error.max(),1.e-6)
            self.assertEqual(candidate.thickness,10.)
        with self.assertRaises(ValueError):
            reseat(s,[1,0,0],.6)

    def test_double_lip(self):
        from layer_clearance import sections
        bars = [tr.creation.box([1.,1.,.1]).apply_translation([0.,0.,h])
                for h in [-.35,.35]]
        bars.append(tr.creation.box([1.,.1,.7]).apply_translation([0.,.38,0.]))
        mesh = tr.util.concatenate(bars)
        a = sections(mesh,[[0.,-.8,0.]],[0,1,0],[0,0,1],
                     np.arange(0.,1.5,.021),[-.35,0.,.35],1.8)
        np.testing.assert_allclose(a['inset'],[[.3,1.13,.3]],atol=1.e-6)
        self.assertAlmostEqual(a['station'][0],.30,delta=.011)
        self.assertTrue(a['end_valid'].all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            envelope(None,[[0,0,0]],[0,0,0],1.)
        with self.assertRaises(ValueError):
            leading_edge(None,[[0,0,0]],[0,1,0],[0,1,0],[1,2],1.)
        with self.assertRaises(ValueError):
            leading_edge(None,[[0,0,0]],[1,0,0],[0,1,0],[2,1],1.)


if __name__ == '__main__':
    unittest.main()
