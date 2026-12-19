# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from feature_scan import scan


def block(x,y,z,w,h,d):
    return tr.creation.box(extents=(w,h,d)).apply_translation([x,y,z])


def recess():
    # A single mesh with a recessed band across its broad face.
    return tr.util.concatenate([block(0,0,0,8,4,.7),
        block(-2.4,0,.55,3.2,4,.4),block(2.4,0,.55,3.2,4,.4)])


def reasons(report):
    return {k for v in report['views'] for r in v['rows'] for k in r['review']}


class LocalEvidence(unittest.TestCase):
    def test_recess_and_extra(self):
        raw=recess()
        flat=block(0,0,.2,8,4,1.1)
        a=scan(raw,flat,144)
        self.assertIn('lost',reasons(a))
        self.assertIn('near',reasons(a))
        b=scan(flat,raw,144)
        self.assertIn('invented',reasons(b))
        self.assertIn('far',reasons(b))
        self.assertTrue(any('lost' in r['review'] for v in a['views']
            if v['eye'][2]>.98 for r in v['rows']))
        self.assertTrue(any(p['kind']=='lost' for v in a['views'] for p in v['priority']))

    def test_crest_preserved_and_camera_lock(self):
        raw=recess()
        a=scan(raw,raw.copy(),110)
        self.assertEqual(a['status'],'no_trigger')
        self.assertFalse(reasons(a))
        self.assertTrue(any('reference' in r for v in a['views'] for r in v['rows']))
        b=scan(raw,None,110)
        c=scan(raw,block(0,0,0,12,9,2),110)
        for report in [b,c]:
            for v,w in zip(a['views'],report['views'],strict=True):
                for key in ('eye','step','first_origin','shape'):
                    self.assertEqual(v[key],w[key])
        self.assertEqual(len(b['views']),10)

    def test_cover_exposed_despite_near_identical_depth(self):
        raw = block(0,0,0,6,4,2)
        protrusion = block(.8,0,.96,1.2,1.6,.081)
        model = tr.util.concatenate([raw,protrusion])
        source_ids = np.zeros(len(raw.faces),dtype=int)
        dst_ids = np.r_[source_ids,np.ones(len(protrusion.faces),dtype=int)]
        owners = (source_ids,['outer'],dst_ids,['shell','inner'])
        rules = [dict(source='outer',parts=['inner'])]
        result = scan(raw,model,112,ownership=owners,rules=rules)
        self.assertEqual(result['status'],'review')
        self.assertGreater(result['occluded_samples'],0)
        self.assertTrue(any('inner' in r['owners'] for v in result['views'] for r in v['rows']))
        tucked = tr.util.concatenate([raw,protrusion.copy().apply_translation([0,0,-.2])])
        self.assertEqual(scan(raw,tucked,112,ownership=owners,rules=rules)['status'],'no_trigger')
        with self.assertRaisesRegex(ValueError,'Unknown occlusion'):
            scan(raw,model,112,ownership=owners,rules=[dict(source='other',parts=['inner'])])

    def test_rotated_bore_and_cap(self):
        raw=tr.creation.annulus(r_min=.43,r_max=1.3,height=.86,sections=48)
        filled=tr.creation.cylinder(radius=1.3,height=.86,sections=48)
        for scale in (.08,19.):
            t=tr.transformations.rotation_matrix(.84,[.4,.2,.6])
            a,b=[obj.copy().apply_transform(t).apply_scale(scale) for obj in (raw,filled)]
            self.assertEqual(scan(a,a.copy(),112)['status'],'no_trigger')
            self.assertIn('filled',reasons(scan(a,b,112)))
            self.assertIn('missing',reasons(scan(b,a,112)))

if __name__=='__main__':
    unittest.main()
