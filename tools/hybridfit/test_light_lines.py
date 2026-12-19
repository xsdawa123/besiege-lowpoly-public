# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from .light_lines import compare


def hood(shift=0.):
    y=np.linspace(-1,1,81)
    vertices=[[x,h,-.5*(h-shift)**2] for h in y for x in (-1,1)]
    faces=[[a,b,c] for j in range(0,2*len(y)-2,2)
           for a,b,c in [(j,j+1,j+2),(j+1,j+3,j+2)]]
    m=tr.Trimesh(vertices,faces,process=False)
    m.vertex_normals=tr.unitize([[0,h-shift,1] for _,h,_ in vertices])
    return m


def strips(levels):
    """Independent planar facets with real hard edges, ordered top to bottom."""
    v=[];f=[]
    for (top,z0),(bottom,z1) in zip(levels,levels[1:]):
        j=len(v)
        v.extend([[-1,bottom,z1],[1,bottom,z1],[-1,top,z0],[1,top,z0]])
        f.extend([[j,j+1,j+2],[j+1,j+3,j+2]])
    return tr.Trimesh(v,f,process=False)


class LightLines(unittest.TestCase):
    def check_pair(self,a,b,**overrides):
        args=dict(center=[0,0,0],eye=[0,0,1],scan=[0,-1,0],width=1.4,height=1.55,
                  columns=11,samples=100,lights=[[0,1,0],[0,3,0]],max_jump=.06)
        args.update(overrides)
        return compare(a,b,**args)

    def test_shift_with_identical_outline(self):
        result=self.check_pair(hood(),hood(.125))
        self.assertEqual(result['missing_hits']+result['extra_hits'],0)
        for r in result['lights']:
            self.assertEqual(r['paired'],11)
            self.assertAlmostEqual(r['error']['mean'],.125,places=4)
            self.assertAlmostEqual(r['error']['signed_shift'],-.125,places=4)

    def test_hard_ridge_and_extra_fold(self):
        a=strips([(1,0),(0,.5),(-1,0)])
        b=strips([(1,0),(.4,.3),(0,.1),(-.4,.3),(-1,0)])
        same=self.check_pair(a,a)['lights'][0]
        self.assertEqual(same['error']['peak'],0)
        result=self.check_pair(a,b)['lights'][0]
        self.assertEqual(result['candidate_multiple'],11)
        self.assertIsNone(result['error'])
        self.assertEqual(result['extra'],list(range(11)))

    def test_no_intersection_and_occlusion(self):
        a=hood()
        b=hood()
        b.apply_translation([4,0,0])
        r=self.check_pair(a,b)
        self.assertEqual(r['missing_hits'],r['rays'])
        self.assertIsNone(r['lights'][0]['error'])
        top=strips([(1,0),(0,.5)])
        lower=strips([(0,-.5),(-1,-1)])
        row=self.check_pair(a,tr.util.concatenate([top,lower]))['lights'][0]
        self.assertEqual(row['missing'],list(range(11)))

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            self.check_pair(hood(),hood(),eye=[0,1,0])
