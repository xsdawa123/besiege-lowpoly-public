# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr

from rim_events import edges, scan


class EventTest(unittest.TestCase):
    def setUp(self):
        self.ref = np.full((9,13), 3.)
        self.left = np.indices(self.ref.shape)[1]<6
        self.owner = self.left.astype(int)
        self.n = np.zeros(self.ref.shape+(3,))
        self.n[...,2] = 1.

    def test_step_and_missing(self):
        d = self.ref.copy()
        d[self.left] += .2
        found, bg = edges(d,self.owner,self.n,self.ref,self.n,.1)
        self.assertEqual(found,{(0,1,'step'):9})
        self.assertEqual(bg,0)
        d[:,6] = np.nan
        found,bg = edges(d,self.owner,self.n,self.ref,self.n,.1)
        self.assertEqual(bg,9)
        self.assertFalse(found)

    def test_exclude_reference_features(self):
        n = self.n.copy()
        n[self.left] = [0.,1.,0.]
        found,_ = edges(self.ref,self.owner,n,self.ref,self.n,.1)
        self.assertEqual(found,{(0,1,'angle'):9})
        found,_ = edges(self.ref,self.owner,n,self.ref,n,.1)
        self.assertFalse(found)

    def test_one_piece(self):
        m = tr.creation.box()
        out = scan(m,{'box':m},[[0,0,1],[1,0,0]],64)
        self.assertEqual(out['events'],0)
        self.assertFalse(sum(r['background'] for r in out['views']))
        with self.assertRaises(ValueError):
            scan(m,{'box':m},[],64)


if __name__ == '__main__':
    unittest.main()
