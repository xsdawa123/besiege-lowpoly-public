# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest

import numpy as np

from hybridfit.surface import Spec, Surface
from rail_contact import contact_moves, resized, tip_move
from rail_fit import deform, matches


def sheet(x, y, width, height, rise):
    p = np.array([[x,y,rise], [x+width,y,rise],
                  [x+width,y+height,rise], [x,y+height,rise]], float)
    return Spec(p, (p+np.roll(p,-1,axis=0))/2)


class ContactTests(unittest.TestCase):
    def test_preserve_arc_and_recompute_grid(self):
        item = sheet(0,0,6,2,0)
        item.mids[0,2] += .013
        item.mids[1,2] += .006
        for ratio in [.5, 3.]:
            scaled = resized(item, ratio)
            self.assertFalse(Surface(scaled).edges[0].straight)
            self.assertTrue(Surface(scaled).edges[1].straight)
            self.assertEqual(scaled.thickness,item.thickness)
            self.assertTrue(np.allclose(scaled.nodes,item.nodes*ratio))
            self.assertNotEqual(Surface(scaled).width,Surface(item).width)
        self.assertAlmostEqual(item.mids[0,2],.013)
        for ratio in [0,-1,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                resized(item,ratio)

    def test_short_against_long_with_locked_partner(self):
        a,b = sheet(0,0,2,4,0), sheet(2.03,1,1,1,.02)
        surfaces = dict(left=Surface(a),right=Surface(b))
        self.assertFalse(list(matches(surfaces,set(surfaces),.2)))
        partial = [('left',1,(1+t)/4,'right',3,1-t,[0,0,1])
                   for t in np.linspace(.01,.99,5)]
        move = contact_moves(surfaces,[],[],.06,fixed={'left'},partial=partial)
        self.assertEqual(set(move),{'right'})
        result = deform(b, move['right'])
        self.assertLess(result.nodes[0,0],2)
        self.assertLess(abs(result.nodes[0,2]),.003)
        self.assertLessEqual(np.linalg.norm(result.nodes-b.nodes,axis=1).max(),.060001)

    def test_scale_independent_and_invisible(self):
        for ratio in [.25,1.,2.]:
            s = [resized(q,ratio) for q in (sheet(0,0,2,1,0),sheet(2.02,0,2,1,.04))]
            m = {i: Surface(p) for i,p in enumerate(s)}
            p = list(matches(m,set(m),.12*ratio))
            self.assertEqual(contact_moves(m,p,[0],.05*ratio),{})
            u = contact_moves(m,p,[1],.05*ratio)
            left,right = [deform(a,u[i]) for i,a in enumerate(s)]
            self.assertGreater(left.nodes[1,0],right.nodes[0,0])
            self.assertLess(abs(left.nodes[1,2]-right.nodes[0,2]),.003*ratio)

    def test_tip_taper_and_clamp(self):
        for t, edge, hot in [(0.02,3,2),(.94,1,0)]:
            j, v = tip_move(0, t, [0,0,0], [.08,0,.01], [0,0,1], .02, .01, .06)
            self.assertEqual(j,edge)
            self.assertAlmostEqual(v[hot,0],.06)
            self.assertAlmostEqual(v[2-hot,0],.03)
            self.assertTrue(np.allclose(v[:,2],0))
        with self.assertRaises(ValueError):
            tip_move(1, .5, [0,0,0], [.01,0,0], [0,0,1], .01, 0, .02)

    def test_invalid_correspondence(self):
        s = Surface(sheet(0,0,1,1,0))
        with self.assertRaises(ValueError):
            contact_moves({0:s},[],[],.04,partial=[(0,0,.1,0,3,.8,[0,0,1])])


if __name__ == '__main__':
    unittest.main()
