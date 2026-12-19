# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from surface_priority import inspect, classify, relief, queue, marks


def slab(x, width, top=0., slope=0.):
    b = tr.creation.box([width, 2.8, .6])
    b.apply_translation([x,0.,top-.3])
    b.vertices[:,2] += slope*b.vertices[:,0]
    return b


def pair(gap=0, step=0, slope=0):
    return {str(i):slab(i*(1+gap/4),2-gap/2,i*step/2,i*slope) for i in (-1,1)}


class SurfacePriority(unittest.TestCase):
    def test_contact_gap_and_replay(self):
        src=slab(0,4)
        # A slit narrower than one coarse pixel.
        old = pair(.014)
        now = pair()
        a = inspect(src,old,now,pixels=96)
        self.assertGreater(a['summary']['runs'].get('through',0),0)
        self.assertTrue(any(t.get('before')=='clear' and t['kind']=='through' for t in a['lines']))
        b = inspect(src,now,old,pixels=96)
        self.assertEqual(b['summary']['runs'],{})
        self.assertTrue(any(t.get('before')=='through' and t['kind']=='clear' for t in b['lines']))

    def test_crease_step_and_source_exceptions(self):
        for shape, risk in [(pair(slope=.2),'crease'),(pair(step=.029),'step'),(pair(.17),'through')]:
            src=slab(0,4)
            a=inspect(src,shape,pixels=96)
            self.assertIn(risk,a['summary']['runs'])
            # Real gap and real sharp ridge must survive.
            ref=tr.util.concatenate(list(shape.values()))
            b=inspect(ref,shape,pixels=96)
            self.assertEqual(b['summary']['status'],'no_trigger')

    def test_same_owner_and_scale(self):
        for size in (.02,12):
            src=slab(0,4).apply_scale(size)
            bad=tr.util.concatenate(list(pair(step=.028).values())).apply_scale(size)
            a=inspect(src,{'any label':bad},pixels=96)
            self.assertIn('step',a['summary']['runs'])
            self.assertTrue(any(r['owners']==['any label'] for r in a['lines']))

    def test_relief_and_freeze(self):
        src=tr.util.concatenate([slab(0,4),slab(-1.12,1.76,.125),slab(1.12,1.76,.125)])
        trial={'box':slab(0,4,.125)}
        a=inspect(src,pixels=112)
        extras=tr.Trimesh(np.vstack([src.vertices,[500,-700,0]]),src.faces,process=False)
        b=inspect(extras,trial,{'original':src.copy()},pixels=112)
        self.assertTrue(a['landmarks'])
        self.assertEqual(a['views'],b['views'][:len(a['views'])])
        for m,n in zip(a['landmarks'],b['landmarks']):
            for key in m:
                self.assertEqual(m[key],n[key])
        self.assertGreater(b['summary']['regressed'],0)
        self.assertIn('flattened',b['summary']['states'])
        ref=relief(np.array([2.,2.4,2.]),.1)
        self.assertEqual(relief(np.array([2.,1.8,2.]),.1,ref)['state'],'inverted')
        mask=np.zeros((50,60))
        mask[:,30]=1
        mask[:,31]=np.nan
        self.assertFalse(list(marks(mask,1)))

    def test_states(self):
        z=np.zeros((5,25))
        b=z.copy()
        b[1,12]=np.nan
        b[2,12]=1.
        b[3,11:]=.35
        b[4,12:]=np.arange(13)*.05
        self.assertEqual(list(classify(z,b)),['clear','through','ridge_or_cut','step','crease'])
        z[1:,12]=np.nan
        self.assertEqual(list(classify(z,b))[1:],['unresolved']*4)

    def test_lighting_has_priority_even_when_all_scores_pass(self):
        src=slab(0,4)
        a=inspect(src,{'shell':src},pixels=96)
        audit=dict(count=1,ownership={'shell':dict(region='skin')},features=dict(interior_cuts=0),
                   direction_losses=[],flags=[])
        scan=dict(cuts=dict(runs=[]),shading=dict(jumps=[dict(part='shell')],interruptions=[],paired=1),
                  folds={},risks=[],comparable=1)
        plan=queue(a,scan,audit)
        self.assertIn('jumps',plan['surface_first']['skin'])
        self.assertEqual(plan['summary']['status'],'hold_surface')


if __name__=='__main__':
    unittest.main()
