"""Regression checks. Tests use only synthetic geometry."""
import unittest,tempfile
from pathlib import Path
import numpy as np, trimesh as tr
from geometry import Scene
from .auto import choose
from .codec import load,checked
from .surface import read_bsg,Spec
class Regression(unittest.TestCase):
    @staticmethod
    def mixed():
        xx,yy=np.meshgrid(np.linspace(-2,2,29),np.linspace(-1,1,23))
        x,y=xx.ravel(),yy.ravel()
        a=np.arange(len(x)).reshape(xx.shape)
        A,B,C,D=[v.ravel() for v in (a[:-1,:-1],a[:-1,1:],a[1:,:-1],a[1:,1:])]
        m=tr.Trimesh(np.c_[x,y,.16*x*x+.13*y*y+.06*x*y],np.vstack([np.c_[A,B,C],np.c_[B,D,C]]))
        return tr.util.concatenate([m,tr.creation.box().apply_translation([-4,0,0]),tr.creation.cylinder(radius=.6,height=2).apply_translation([4,0,0])])
    def test_rotate_and_save(self):
        m=self.mixed()
        m.apply_transform(tr.transformations.rotation_matrix(1.148,[1,2,3]))
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            np.savez(d/'mesh.npz',v=m.vertices,f=m.faces,offsets=[0,len(m.faces)])
            (d/'input.json').write_text('{"groups":["test"]}')
            s=Scene(d)
            with self.assertRaises(ValueError):s.auto(m,factor=1,budget=2)
            self.assertFalse(s.items)
            s.auto(m,factor=1)
            self.assertCountEqual([i['kind'] for i in s.labels],['coons','prism4','circle'])
            s.box(-1,1,-1,1,-2,-1)
            s.save(d/'out')
            self.assertEqual(len(list(read_bsg(d/'out/skins.blocks.xml'))),4)
            self.assertEqual(len(load(d/'out/skins.json')['records']),4)
    def test_keep_hole(self):
        m=tr.creation.annulus(.5,1,.2,sections=64)
        m.update_faces(m.face_normals[:,2]>.9);m.remove_unreferenced_vertices()
        with self.assertRaises(ValueError):choose(m)
    def test_scale(self):
        q=np.eye(3)
        with self.assertRaises(ValueError):checked(Spec(q,q,scale=(.000032,)*3))
    def test_fold(self):
        z=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,1,1],[0,1,1]],float)
        m=tr.Trimesh(z,[[0,1,2],[0,2,3],[3,2,4],[3,4,5]])
        self.assertEqual([k for s,k in choose(m)[0]],['flat','flat'])
if __name__=='__main__':unittest.main()
