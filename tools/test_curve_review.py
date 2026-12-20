# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
from curve_review import evaluate,corner_mesh
from hybridfit.test_light_lines import hood
class Checks(unittest.TestCase):
    def test_screen(self):
        a=hood()
        w=[dict(name='patch',min_fraction=.9,max_shift=.05,
                window=dict(center=[0,0,0],eye=[0,0,1],scan=[0,-1,0],width=1.4,height=1.55,
                            columns=11,samples=100,lights=[[0,1,0],[.25,1,.15]],max_jump=.06))]
        src=corner_mesh(a,a.vertex_normals[a.faces])
        check=lambda b:evaluate(src,b,w)['patch']['review']
        self.assertFalse(check(a))
        from curve_review import run
        cfg=dict(light_windows=w)
        result=run(None,src,hood(.125),cfg)
        self.assertEqual(result['candidate_only'],['patch'])
        shifted=hood().apply_translation([0,4,0])
        result=run(None,shifted,shifted,cfg)
        self.assertIn('patch',result['reference_self_review'])
        self.assertIn('patch',result['review'])
        self.assertFalse(result['candidate_only'])
        self.assertTrue(check(hood(.125)))
        self.assertTrue(check(hood().apply_translation([0,4,0])))
        w[0]['window']['lights']=[[0,1,0],[0,2,0]]
        with self.assertRaises(ValueError):check(a)


    def test_split(self):
        from hybridfit.axis_cylinder import cylinder
        from hybridfit.codec import sample,entry
        from curve_review import split_display
        import numpy as np
        sp=cylinder([0,0,0],[1,0,0],.5,5.)
        m=sample(sp,5.)
        after=split_display({'c':m},{'c':entry(sp,'circle',['c'])})
        self.assertEqual(len(m.faces),len(after.faces))
        self.assertGreater(len(after.vertices),len(m.vertices))
        np.testing.assert_allclose(m.bounds,after.bounds)
        self.assertAlmostEqual(m.area,after.area)
    def test_solver_group(self):
        from curve_review import unplanned
        from hybridfit.codec import entry,prism
        def tile(i):
            return entry(prism([[i,0,0],[i+1,0,0],[i+1,1,0],[i,1,0]],[0,0,.1]),'prism4',[])
        records={str(i):tile(i) for i in range(4)}
        def pair(i):
            return dict(a=[str(i),1,1],b=[str(i+1),3,1],solve='s',design='shared')
        cfg=dict(seams=[pair(0),pair(2)])
        self.assertEqual(unplanned(records,cfg),[['1/1','2/3']])
        cfg['seams'].append(pair(1))
        self.assertEqual(unplanned(records,cfg),[])
