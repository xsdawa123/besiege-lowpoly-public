import unittest
import numpy as np
import trimesh as tr
from support_check import support_gate, profile


class TestSupport(unittest.TestCase):
    def test_base_missing_on_one_side(self):
        for factor in (.2, 1., 4.):
            ref = tr.creation.box([5,1,5])
            for drop in (.0,.12):
                pieces = {}
                for name, x, y in [('left',-1.25,0),('right',1.25,-drop)]:
                    pieces[name] = tr.creation.box([2.502,1,5]).apply_translation([x,y,0])
                turn = tr.transformations.rotation_matrix(.47,[0,1,0])
                for m in pieces.values():
                    m.apply_transform(turn).apply_scale(factor)
                report = {'issues':[]}
                support_gate(pieces,ref.copy().apply_scale(factor),
                             dict(center=[0,0],radii=[factor,1.4*factor],
                                  nodes=list(pieces),max_error=.035*factor),report)
                self.assertEqual(report['issues'],['support'] if drop else [])
                self.assertAlmostEqual(report['support']['recess'],drop*factor,places=5)

    def test_incomplete_and_invalid(self):
        m=tr.creation.box()
        r={'issues':[]}
        support_gate({'pad':m},m,dict(center=[0,0],radii=[.1,.8],
                                      nodes=['pad'],max_error=.3),r)
        self.assertTrue(r['support']['misses'])
        self.assertEqual(r['issues'],['support'])
        with self.assertRaises(ValueError):
            profile(m,m,[0,0],[1,.5])

if __name__=='__main__':
    unittest.main()
