# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import trimesh as tr
from context_review import classify, scan, profile_bends
from parts import read

class ContextReview(unittest.TestCase):
    def test_return(self):
        a=np.ones((16,32))
        for dx in (1.,np.inf):
            b=a.copy()
            b[:,9:11]+=dx
            m,_=classify(a,b,.02,.04)
            self.assertEqual(m['slit'].sum(),32)
            self.assertTrue(m['new_step'].any())
            self.assertEqual(m['missing'].sum(),32 if np.isinf(dx) else 0)
            for dx in classify(b,b,.02,.04)[0].values():
                self.assertFalse(dx.any())
    def test_preserve_opening_and_step(self):
        a=np.ones((12,16))
        a[:,10:]=np.inf
        a[4:,:9]+=2
        b=a.copy()
        b[:,10:]=1
        b[4:,:9]=1
        m,_=classify(a,b,.01,.035)
        self.assertEqual(m['filled'].sum(),72)
        self.assertTrue(m['lost_step'].any())
        self.assertFalse(m['slit'].any())
    def test_oblique_scan(self):
        for size in (.03,19.):
            a=tr.creation.box([size*4,size,size*2])
            a.apply_transform(tr.transformations.rotation_matrix(.51,[1,3,-4]))
            with TemporaryDirectory() as tmp:
                q=scan(a.triangles,np.zeros(len(a.faces),int),['shell'],{'s_0':a},Path(tmp),72)
                self.assertFalse(any(q.values()))
                self.assertEqual(len(read(Path(tmp)/'context.json')['views']),10)
    def test_occluding_plate(self):
        a=tr.creation.box([4,3,1])
        c=tr.creation.box([1,1,.3]).apply_translation([0,0,1])
        with TemporaryDirectory() as tmp:
            scan(a.triangles,np.zeros(len(a.faces),int),['shell'],{'box':a,'lid':c},Path(tmp),96)
            r=read(Path(tmp)/'context.json')
            self.assertTrue(any(w['hit']=='lid' for v in r['views'] for w in v['witness'].get('proud',[])))

    def test_fold_preserved_or_lost(self):
        x=np.arange(-15,16,dtype=float)[None,:]*np.ones((25,1))
        ridge=np.abs(x)*.35
        for scale in [.01,100]:
            clean,ok=profile_bends(ridge*scale,(ridge+3)*scale,scale)
            self.assertTrue(ok[:,15].all())
            self.assertFalse(any(t.any() for t in clean.values()))
            for a,b in [(ridge,0*x),(0*x,ridge)]:
                m,_=profile_bends(a.T*scale,b.T*scale,scale)
                self.assertTrue(m['bend'][15,:].all())
                self.assertTrue(m['slope'][6,:].all())
    def test_window_and_stepped_wall(self):
        src=np.zeros((20,40))
        for deep in (np.inf,100.,np.nan):
            dst=src.copy()
            dst[:,10:12]=deep
            dst[:,12:]+=12
            m,ok=profile_bends(src,dst,1)
            self.assertEqual(ok[:,10:12].any(),np.isfinite(deep))
            self.assertFalse(any(t.any() for t in m.values()))
    def test_profile_invalid(self):
        a=np.ones((7,7))
        for kwargs in [dict(radii=(0,)),dict(degrees=90)]:
            with self.assertRaises(ValueError):profile_bends(a,a,1,**kwargs)
        with self.assertRaises(ValueError):profile_bends(a,a[:,1:],1)
