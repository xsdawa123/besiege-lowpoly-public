# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from profile_evidence import border_pairs, interior_cuts, relief_report, displacement_samples


class EvidenceTests(unittest.TestCase):
    def test_backing_slot_and_actual_opening(self):
        y,x=np.indices((48,67))
        smooth=.4*x+.2*y
        for ref in (smooth,smooth.T):
            dst=ref.copy()
            dst[12:30,17]+=9
            self.assertEqual(interior_cuts(ref,dst,1,90).sum(),18)
            self.assertFalse(interior_cuts(dst,dst,1,90).any())
            dst[12:30,17]=np.nan
            self.assertEqual(interior_cuts(ref,dst,1,90).sum(),18)
            self.assertFalse(interior_cuts(dst,dst,1,90).any())
            # The flanks alone would bridge an offset source opening.
            slotted=ref.copy()
            slotted[12:30,18]=np.nan
            self.assertFalse(interior_cuts(slotted,dst,1,90).any())

    def test_interior_feature_with_identical_outline(self):
        a=np.zeros((100,90))
        b=a.copy()
        b[35:72,32:56]=5.
        self.assertTrue(relief_report(b,a,1.)[0]['missed'])
        self.assertTrue(relief_report(a,b,1.)[0]['extra'])
        self.assertFalse(relief_report(b,b,1.)[0]['missed'])
        self.assertFalse(interior_cuts(a,a+10.,1,100).any())

    def test_expansion_direction_and_unmatched_background(self):
        mask=np.zeros((40,60),bool)
        mask[10:-10,15:-15]=True
        ref=mask.copy()
        ref[:,44:48]=mask[:,44:45]
        pts,normal,change=border_pairs(ref,mask,6)
        self.assertTrue(np.all(change[pts[:,1]==15]==0))
        self.assertTrue(np.any(change>2.9))
        self.assertFalse(len(border_pairs(~np.ones_like(mask),mask,10)[0]))

    def test_advice_is_scale_independent(self):
        for scale in (1.,17.):
            base=tr.creation.box([1.,1.,1.]).apply_scale(scale)
            original=tr.creation.box([1.08,1.,1.]).apply_scale(scale)
            rows=displacement_samples(original,{'one':base},np.eye(3),144)
            self.assertTrue(np.isfinite(rows).all())
            self.assertTrue((rows[:,7]==0).all())
            self.assertTrue(.028<rows[:,6].max()/scale<.05)
            self.assertTrue(np.all(rows[:,9]>=0))

    def test_rigid_fit_and_insufficient_views(self):
        from profile_evidence import suggest_patch
        v=np.indices((2,4,5)).reshape(3,-1).T.astype(float)
        a=np.zeros((len(v)*3,10))
        a[:,:3]=np.repeat(v,3,axis=0)
        a[:,3:6]=np.tile(np.eye(3),(len(v),1))
        a[:,6]=a[:,3:6]@[.02,-.02,.04]
        a[:,8]=np.arange(len(a))%3
        first=suggest_patch(a,v,(4,3))
        self.assertTrue(np.all(first[:,0]>0) and np.all(first[:,1]<0))
        a[:,:3]*=9
        a[:,6]*=9
        np.testing.assert_allclose(suggest_patch(a,v*9,(4,3)),9*first)
        with self.assertRaises(ValueError):
            suggest_patch(a[::3],v*9,(4,3))

    def test_audit_keeps_real_slot(self):
        from feature_scan import scan
        from test_feature_scan import block
        ref=block(0,0,0,8,4,1)
        dst=tr.util.concatenate([block(s*2.04,0,0,3.92,4,1) for s in (-1,1)])
        turn=tr.transformations.rotation_matrix(.49,[.1,1,.2])
        for _ in range(2):
            ref.apply_transform(turn)
            dst.apply_transform(turn)
            report=scan(ref,dst,144)
            self.assertGreater(report['interior_cuts'],0)
            self.assertTrue(any(c['misses'] for v in report['views'] for c in v['profile']['cuts']))
            self.assertEqual(scan(dst,dst.copy(),144)['interior_cuts'],0)
