import unittest
from types import SimpleNamespace
import numpy as np,trimesh as tr
from relief_cast import ring,paired_radii
from relief_slot import measure
from relief import solid
from interfaces import project

class TestRelief(unittest.TestCase):
    def test_disc_is_not_a_ring(self):
        m=tr.creation.cylinder(1,1,sections=48)
        with self.assertRaises(ValueError):paired_radii(m.vertices[:,[0,2,1]],np.zeros(2),1.)
    def test_fit_translated_and_scaled(self):
        for s in [.7,1.,2.5]:
            x,z=2.8*s,-1.31*s
            t=np.arange(36)*np.pi/18
            p=np.vstack([np.c_[x+r*np.cos(t),np.zeros_like(t),z+r*np.sin(t)] for r in (s,1.22*s)])
            y,a,b=paired_radii(p,[x,z],1.2*s)
            np.testing.assert_allclose([a,b],[s,1.22*s],rtol=1e-6)
            segments=[solid(sp,4) for sp in ring(4,[x,z],y,a,b,.12*s,.23*s)]
            for m in segments:
                self.assertGreater(np.linalg.norm(m.vertices[:,[0,2]]-[x,z],axis=1).min(),.92*s)
    def test_thin_slot(self):
        cfg=dict(origin=[0,0,0],col=[1.,0,0],row=[0,0,1.],step=.005,size=[200,100],tolerance=.04,min_span=.08,parts=[0])
        def box(a,b,h):
            m=tr.creation.box([1,h,b-a])
            m.apply_translation([.5,h/2,(a+b)/2]);return m.triangles
        v=np.concatenate([box(0,.249,.5),box(.252,.5,.5),box(0,.5,.14)])
        v[:,:,2]+=v[:,:,0]*.004
        a=project(v,cfg)
        lines,y,_=measure(SimpleNamespace(tri=v,ids=np.zeros(len(v))),cfg,a,np.full_like(a,.5))
        np.testing.assert_allclose(lines,[[.004,.249],[.004,.252]],atol=.0001)
        self.assertAlmostEqual(y,.14)
if __name__=='__main__':unittest.main()
