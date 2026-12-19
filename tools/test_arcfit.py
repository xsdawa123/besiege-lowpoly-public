import unittest
from pathlib import Path
import numpy as np
from arcfit import discover,metrics,patch,cp,spin,length
from hybridfit.codec import Spec,entry
from roof_fit import overlap
from shapely.geometry import box
import trimesh as tr
class ArcTest(unittest.TestCase):
    def test_intersection_inside_not_just_corners(self):
        top=tr.creation.box([1,.1,1])
        other=tr.creation.box([.06,.07,.1])
        other.apply_translation([.1,.025,.1])
        zone=box(-1,-1,1,1)
        self.assertAlmostEqual(overlap(top,other,zone)[:,2].max(),.01)
        other.apply_translation([0,-.025,0])
        self.assertLess(overlap(top,other,zone)[:,2].max(),0.)
    def test_cross_group_and_rotated_controls(self):
        rec={};labels={}
        # Non-vehicle synthetic frustum, split across arbitrary group names.
        for i in range(3):
            lo=i*.69;hi=lo+.69
            def at(a,r,y):return np.array([r*np.sin(a),y,-r*np.cos(a)])
            q=np.array([at(lo,1,0),at(hi,1,0),at(hi,.59,.56),at(lo,.59,.56)])
            m=np.array([at((lo+hi)/2,1,0),at(hi,.854,.3),at((lo+hi)/2,.59,.56),at(lo,.854,.3)])
            for s in [1,-1]:
                key=str((s,i))
                u,v=[np.roll(g,-i,0)*[s,1,1] for g in (q,m)]
                rec[key]=entry(Spec(u,v,pos=u[0],scale=[.002]*3,thickness=10.),'coons',[key])
                labels[key]=dict(layer='one',zone='section'+str(i))
        data=dict(records=rec,game_units_per_source=1.)
        arcs=list(discover(data,labels))
        self.assertEqual(len(arcs),1)
        arc=arcs[0]
        predicted=spin(patch(cp(arc.q[None],arc.order),arc.t[None],arc.N),-arc.order)
        np.testing.assert_allclose(predicted,arc.actual(),atol=3e-6)
        for k in arc.neg:labels[k]['layer']='different'
        self.assertEqual(len(list(discover(data,labels))),0)
if __name__=='__main__':unittest.main()
