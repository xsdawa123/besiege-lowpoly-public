# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from hybridfit.codec import Spec
from join_trial import propose


def sheets():
    out = {}
    for i,x in enumerate((0.,2.03)):
        q = np.array([[x,0,0],[x+2,0,0],[x+2,1,0],[x,1,0]])+[0,0,i*.02]
        out[str(i)] = Spec(q, (q+np.roll(q,-1,axis=0))/2, scale=[.008]*3, thickness=10)
    return out


def slab(x,w):
    return tr.creation.box([w,1,.16]).apply_translation([x,.5,0])


class Trial(unittest.TestCase):
    def test_repair_while_locked(self):
        for factor in (.5,3.):
            units=sheets()
            copy=units['0'].nodes.copy()
            src=slab(2.015,4.03).apply_scale(1/factor)
            fixes,log=propose(src,units,('0',1,'1',3),factor,[0,0,1],.065/factor,fixed=['0'])
            self.assertEqual(log['reason'],'local_trial_only')
            self.assertEqual(set(fixes),{'1'})
            self.assertTrue(np.array_equal(copy,units['0'].nodes))
            new=log['attempts'][log['selected']]
            for old,test in zip(log['before']['views'],new['views']):
                self.assertGreater(old['misses'],0)
                self.assertEqual(test['misses'],0)
                self.assertLess(test['mean'],old['mean'])

    def test_real_opening_is_not_welded(self):
        src=tr.util.concatenate([slab(1,2),slab(3.03,2)])
        change,log=propose(src,sheets(),('0',1,'1',3),1,[0,0,1],.06)
        self.assertIsNone(change)
        self.assertIn('source_not_continuous',log['reason'])

    def test_opening_offset_from_center(self):
        # This slot lies between the original non-uniform stations.
        src=tr.util.concatenate([slab(1.061,2.122),slab(3.078,1.904)])
        change,log=propose(src,sheets(),('0',1,'1',3),1,[0,0,1],.065)
        self.assertIsNone(change)
        self.assertIn('source_not_continuous',log['reason'])

    def test_round_trip_then_rescan(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from visual import emit
        from surface_priority import inspect
        src=slab(2.015,4.03)
        units=sheets()
        fixes,log=propose(src,units,('0',1,'1',3),1,[0,0,1],.065,fixed=['0'])
        with TemporaryDirectory() as d:
            def build(name, specs):
                return emit(Path(d)/name,{k:(v,'curve') for k,v in specs.items()},1)
            a=build('old',units)
            b=build('trial',{**units,**fixes})
            report=inspect(src,b,a,pixels=96)
            self.assertTrue(any(x.get('before')=='through' for x in report['lines']))
            self.assertEqual(report['summary']['status'],'no_trigger')

    def test_refuse_wrong_rim_or_no_authority(self):
        src=slab(2.015,4.03)
        for pair in [('0',0,'1',3),('0',1,'1',3)]:
            change,log=propose(src,sheets(),pair,1,[0,0,1],.06,fixed=['0','1'])
            self.assertIsNone(change)


if __name__=='__main__':
    unittest.main()
