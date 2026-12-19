"""Geometry-only regressions, no vehicle or case files."""
import unittest
from scipy.spatial.transform import Rotation
from seams import Face,Spec,engine,strip,match,outer,model_mesh,regenerate,topology
import numpy as np
import trimesh as tr


def example(scale=1.,rotate=False,opening=False,offset=.035):
    R=Rotation.from_rotvec([.43,.92,-.36] if rotate else [0,0,0])
    def slab(lo,hi,z):
        m=tr.creation.box([hi-lo,2,.2])
        m.apply_translation([(lo+hi)*.5,0,z-.1])
        m.apply_transform(tr.transformations.rotation_matrix(0,[0,0,1]))
        m.vertices=R.apply(m.vertices)*scale
        return m
    ref=tr.util.concatenate([slab(-1,-.06,0),slab(.06,1,0)]) if opening else slab(-1,1,0)
    parts=[slab(-1,0,0),slab(0,1,offset)]
    tree=engine(tr.util.concatenate(parts))
    faces={}
    for name,lo,hi,z in [('sun',-1,0,0),('moon',0,1,offset)]:
        q=R.apply([[lo,-1,z-.1],[hi,-1,z-.1],[hi,1,z-.1],[lo,1,z-.1]])*scale
        sp=Spec(q,(q+np.roll(q,-1,axis=0))/2,rot=R.as_quat(),scale=np.array([.001,.001,.01])*scale,thickness=10.)
        faces[name]=outer(name,sp,1,tree,5*scale)
    pair,=match(faces)
    return faces,pair,strip(pair,faces,5*scale,engine(ref)),tree


class Seams(unittest.TestCase):
    def test_planar_step(self):
        for size,rotate in [(1,False),(.5,True),(3,True)]:
            faces,pair,(risk,metric,_),tree=example(size,rotate)
            self.assertFalse(risk)
            self.assertGreater(metric(tree)['jump'],.01)
            fresh=regenerate(faces,[pair],1.)
            model=model_mesh(fresh,{},1,list(fresh))
            self.assertLess(metric(engine(model))['jump'],.0001)

    def test_gap(self):
        self.assertTrue(example(opening=True)[2][0])

    def test_continuous(self):
        _,_,(_,measure,_),tree=example(offset=0)
        self.assertLess(measure(tree)['jump'],.0001)

    def test_floating_part(self):
        with self.assertRaises(ValueError):
            topology({'core':tr.creation.box(),'island':tr.creation.box().apply_translation([2,0,0])},{})


if __name__=='__main__':unittest.main()
