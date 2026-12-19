# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from feature_watch import refine,discover,covered
from local_review import scene,shoot,rays

class Watch(unittest.TestCase):
    def test_scale_and_pose(self):
        mesh=tr.creation.box([2,.2,1])
        for scale in (.004,1,70):
            m=mesh.copy().apply_scale(scale).apply_transform(tr.transformations.rotation_matrix(.38,[1,2,3]))
            r=discover(m.triangles,np.zeros(len(m.faces),int))[0]
            self.assertEqual({p['kind'] for p in r['ranked']},{'crest'})
            self.assertTrue(len(r['ranked']))
    def test_trace(self):
        q=np.array([[0.,0,0],[1,0,0],[1,2,0]])
        self.assertTrue(covered([.4,0,0],q,.01))
        self.assertFalse(covered([.4,1,0],q,.01))
    def test_subpixel(self):
        def sheet(a,b):
            return tr.creation.box([b-a,3,.3]).apply_translation([(a+b)/2,0,0])
        def model(*pieces):
            m=tr.util.concatenate(pieces)
            return scene(m.triangles,np.zeros(len(m.faces),int))
        a=model(sheet(-2,2))
        w=dict(center=[0,0,0],rim=[.77,0,0],eye=[0,0,1],up=[0,1,0],span=[2,2])
        o,d=rays(w,a[1])
        plain=refine(a,a,o,d,33,.005)
        self.assertFalse(plain['failed'])
        self.assertEqual(len(plain['levels']),1)
        for center in [.03125,.140625,-.203125]:
            b=model(sheet(-2,center-.003),sheet(center+.003,2))
            self.assertTrue(np.isfinite(shoot(b,o,d)[0]).all())
            for left,right in [(a,b),(b,a)]:
                r=refine(left,right,o,d,33,.005)
                self.assertTrue(r['failed'])
                self.assertEqual(len(r['levels']),3)
                self.assertLess(r['levels'][1]['cells'],4096)

    def test_common_ray_plane(self):
        w=dict(center=[0,0,-.42],rim=[.324,0,.1],eye=[.18,0,1],up=[0,1,0],span=[1,1])
        o,d=rays(w,np.array([[-1,-1,-1],[1,1,1]]))
        self.assertLess(np.ptp(o@d),1e-10)
