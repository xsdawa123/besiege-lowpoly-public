# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from ray_budget import choose,masks
from test_skin_network import patch
from optics import project
from shared_edges import broken
from profile_repair import apply,extrude,propose
from hybridfit.codec import sample,checked
from surface_search import permitted
from normal_trials import compare
from light_ownership import inspect


class Trial(unittest.TestCase):
    def test_no_average_and_no_double_credit(self):
        # Two panels can claim the same missing pixel but only one may count it.
        r=dict(hit=5,union=10,ref=np.array([True,False,False]),
               old=np.zeros((3,2),bool),owner=np.array([0,1,1]),
               new=np.array([[1,1,0],[1,0,0],[0,1,0]],bool))
        self.assertEqual(choose([r],[1,2,1]),[0,1])
        r['hit']=6
        self.assertEqual(choose([r],[1,2,1]),[1])
        veto=dict(r,ref=np.array([False,False,False]))
        self.assertEqual(choose([r,veto],[1,2,1]),[2])
        self.assertEqual(choose([r],[5,2,1],exclude=[0,2]),[1])

    def test_real_union(self):
        left=tr.creation.box([.8,.8,.1])
        right=left.copy().apply_translation([1,0,0])
        missing=right.copy().apply_translation([0,1,0])
        src=tr.util.concatenate([left,right])
        eyes=[[0,0,1],[1,.4,.5]]
        views=[project(np.array([[-1.,-1.,-1.],[2.,2.,1.]]),eye,110,9) for eye in eyes]
        q=list(masks(src,dict(a=left,b=missing),[('b',right),('b',missing)],views))
        self.assertEqual(choose(q,[3,1]),[0])
        self.assertEqual(choose(q,[3,1],exclude=[0]),[1])

    def test_feature_ownership(self):
        s={'a':patch(0),'b':patch(1)}
        rec={k:dict(kind='curve',grid=[1,1]) for k in s}
        with self.assertRaises(ValueError):
            permitted(s,rec,dict(repair_panels=['b'],locked_panels=['b']))
        with self.assertRaises(ValueError):
            permitted(s,rec,dict(repair_panels=['a'],seams=[dict(a=['a',1,1],b=['b',3,1])]))
        m=extrude(s['a'],1,np.array([.01,0,0]),set())
        with self.assertRaises(ValueError):apply(s,[(m,dict(part='a'))])
        new=apply(s,[(extrude(s['a'],3,np.array([-.01,0,0]),{0,3}),dict(part='a'))])
        self.assertFalse(broken(s,new))
        self.assertIs(s['b'],new['b'])

    def test_true_crease_and_missing_never_score_as_smooth(self):
        a=np.zeros((3,6,4));a[:,:,2]=1
        a[0,3:,2]=0;a[0,3:,1]=1
        b=a.copy();b[1,0]=np.nan
        b[2,3:,2]=0;b[2,3:,0]=1
        good,paired,x=compare(a,b,np.ones(3))
        self.assertFalse(good[0])
        self.assertFalse(paired[1])
        self.assertGreater(x[1],x[2])
        self.assertAlmostEqual(x[2],90)

    def test_crossings_have_owners(self):
        m=sample(patch(0))
        w=dict(center=[.5,.5,0],eye=[0,0,1],scan=[1,0,0],width=.5,height=.6,
               lights=[[0,0,1],[1,0,1]],columns=3,samples=20,max_jump=.01)
        r=inspect(m,{'sheet':m},{'sheet':dict(grid=[1,1])},[dict(name='a',window=w)])
        self.assertEqual(r['a']['visible'],{'sheet':60})
        self.assertEqual(r['a']['exterior_extra'],{})
        self.assertEqual(r['a']['lights'][0]['candidate'],[0]*3)

    def test_source_slit_regression(self):
        from flowlines import screen
        old={'l':patch(0),'r':patch(1.007)}
        geo={k:sample(s) for k,s in old.items()}
        full=tr.util.concatenate(list(geo.values()))
        rec={k:dict(grid=[checked(s).width,checked(s).height]) for k,s in old.items()}
        # A real opening in the reference is not eligible for a closure proposal.
        measured=screen(full,full,geo,rec)
        self.assertFalse(measured['cuts']['runs'])
        solid=tr.creation.box([2.007,1.,.02]).apply_translation([1.0035,.5,0])
        base=screen(solid,full,geo,rec)
        self.assertTrue(base['cuts']['runs'])
        results=propose(old,geo,rec,solid,base['cuts'],{'l'},1,amplitudes=(.7,1.15))
        self.assertTrue(results)
        self.assertEqual(results[0][1]['part'],'l')
        self.assertTrue(results[0][1]['closed'])

    def test_rotation_invariance(self):
        from light_ownership import spans
        rng=np.random.default_rng(59)
        r,_=np.linalg.qr(rng.normal(size=(3,3)))
        a=rng.normal(size=(4,16,4))
        v=rng.normal(size=3)
        b=a.copy()
        b[:,:,:3]=b[:,:,:3]@r
        w=dict(max_jump=.8)
        self.assertTrue(np.array_equal(spans(a,v,w),spans(b,v@r,w)))

    def test_darker_band_is_worse_at_same_peak(self):
        from normal_trials import stripe_error
        a=np.zeros((1,65,4))
        a[:,:,2]=1
        n=np.array([[0,0,1.]])
        across=np.array([[1.,0,0]])
        def width(w):
            b=a.copy()
            b[:,20:20+w,:3]=[1.,0.,0.]
            return stripe_error(a,b,n,across)
        self.assertGreater(width(6)[1][0],width(1)[1][0])

    def test_search_on_box(self):
        from surface_search import propose as search
        from unittest.mock import patch as mocked
        from pathlib import Path
        s={'l':patch(0),'r':patch(1.007)}
        geo={k:sample(v) for k,v in s.items()}
        rec={k:dict(kind='curve',grid=[checked(v).width,checked(v).height]) for k,v in s.items()}
        src=tr.creation.box([2.007,1.,.02]).apply_translation([1.0035,.5,0])
        with mocked('optics.raw_mesh',return_value=src):
            out,report=search(Path('.'),s,geo,rec,dict(repair_panels=['l']),1,'testing')
        self.assertIs(out['r'],s['r'])
        self.assertGreater(report['trials'],0)
        self.assertTrue(report['requires_recheck'])
