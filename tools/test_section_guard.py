# Besiege LowPoly | xsd
import unittest
import numpy as np
import trimesh as tr
from section_guard import compare, losses
from occlusion_review import retest
from inset_fit import measure
from hybridfit.ray import engine


class RadialTests(unittest.TestCase):
    def fixture(self, circular=True):
        spec = dict(name='datum', nodes=['p'], center=[0,0,0], axis=[0,0,1],
                    radius=2., stations=[-.3,.17,.63], circular=circular)
        return spec, tr.creation.cylinder(radius=1., height=2., sections=96)

    def test_rejects_rounding_true_ellipse(self):
        spec,m = self.fixture(False)
        ellipse = m.copy().apply_scale([.66,1.,1.])
        r = compare(ellipse,{'p':ellipse},{'p':m},[spec],'ellipse')
        self.assertIn('peak',losses(r)[0]['metrics'])

    def test_rotated_lobes_and_scale(self):
        for scale in (.1, 10.):
            spec,m = self.fixture()
            bad = m.copy()
            x,y = bad.vertices[:,:2].T
            bad.vertices[:,:2] *= (1+.032*np.cos(4*np.arctan2(y,x)))[:,None]
            T = tr.transformations.rotation_matrix(.87,[.18,.36,.7])
            T[:3,3] = [2,-1,6]
            for obj in (m,bad):
                obj.apply_scale(scale)
                obj.apply_transform(T)
            spec.update(center=T[:3,3],axis=T[:3,2],radius=2*scale,
                        stations=np.asarray(spec['stations'])*scale)
            spec['stations'] = spec['stations'].tolist()
            keep,fail = {'p':m},{'p':bad}
            self.assertFalse(losses(compare(m,keep,keep,[spec],'fixed')))
            report = compare(m,keep,fail,[spec],'negative')
            self.assertIn('fourth',losses(report)[0]['metrics'])
            report[0]['trials'].pop()
            with self.assertRaises(ValueError):
                losses(report)

    def test_opening_and_misalignment(self):
        spec,m = self.fixture()
        shifted = m.copy().apply_translation([.05,0,0])
        self.assertTrue(losses(compare(m,{'p':m},{'p':shifted},[spec],'offset')))
        opened = m.copy()
        opened.update_faces(opened.triangles_center[:,0]<.94)
        self.assertIn('topology',losses(compare(m,{'p':m},{'p':opened},[spec],'hole'))[0]['metrics'])
        with self.assertRaises(ValueError):
            compare(opened,{'p':m},{'p':m},[spec],'hole')

    def test_isolated_boss_and_flat_negative(self):
        base = tr.creation.cylinder(radius=2.,height=.2,sections=64)
        cap = tr.creation.cylinder(radius=.42,height=.5,sections=64)
        spec = dict(center=[0,0,.7],axis=[0,0,1],radius=1.2)
        obs = measure(engine(tr.util.concatenate([base,cap])),spec)
        self.assertAlmostEqual(obs['radius'],.42,delta=.02)
        self.assertAlmostEqual(obs['front'],.45,places=5)
        with self.assertRaises(ValueError):
            measure(engine(base),spec)

    def test_backing_fits_inside_wall(self):
        from inset_fit import backing
        spec,m = self.fixture()
        spec['center'] = [0,0,1]
        params = (engine(m),spec,1.8,.2,1.1,.1,.01)
        option = backing(*params,.85,.02)
        self.assertAlmostEqual(option['depth'],1.8)
        self.assertTrue(.91 < option['radius'] < .99)
        with self.assertRaises(ValueError):
            backing(*params,1.01,.02)

    def test_contour_guard_requires_both_tests(self):
        from contour_guard import losses as veto
        spec,m = self.fixture()
        bad = m.copy().apply_scale([1,.94,1])
        sections = compare(m,{'p':m},{'p':bad},[spec],'veto')
        v = dict(hit=9, union=10, extra=0, missing=1)
        views = [dict(eye=[1-2*(i%2),0,0], shape=[4,4], before=v, after=v) for i in range(16)]
        region = dict(identical=False,members=['p'],views=views)
        audit = dict(method='shared-union-v1', pairs=1, pixels=128, changed=['p'],
                     coverage=['all','unit'], regions=dict(all=region,unit=region))
        self.assertFalse(veto(audit))
        audit['section_guards'] = sections
        self.assertTrue(veto(audit))

    def test_occlusion_vs_visible_failure(self):
        body = tr.creation.box()
        inside = tr.creation.box(extents=[.1]*3)
        tab = inside.copy().apply_translation([0,0,.7])
        src = tr.util.concatenate([body,inside,tab])
        labels = np.repeat(np.arange(3),12)
        mapping = dict(group=labels,piece=labels)
        cfg = dict(detail_checks=[dict(name='c', select={'group':[1,2]},nodes=['tip'])])
        info = dict(pieces=[dict(piece=i,views=[]) for i in (1,2)],
                    source_cover=.0001,tolerance=.002,min_fraction=1)
        for target,outcome in [(src,'visible_pass'),(body,'new_failure')]:
            v = retest(src,{'tip':target},mapping,cfg,dict(regions={'c':info}),'test',8)
            self.assertEqual(v['counts'],{'occluded_in_sample':1,outcome:1})


if __name__ == '__main__':
    unittest.main()
