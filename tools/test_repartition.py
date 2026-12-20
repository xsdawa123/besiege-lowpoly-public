# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
from test_skin_network import patch
from repartition import recut, troughs, recess


class Repartition(unittest.TestCase):
    def test_order_and_exact_boundaries(self):
        s = {'a':patch(0),'b':patch(1)}
        rails = [[[x,y,z] for y in (1,.5,0)] for x,z in [(0,0),(.83,-.5),(2,.2)]]
        p = recut(s,['a','b'],rails,verify=False)
        np.testing.assert_array_equal(p['a'].nodes[2],p['b'].nodes[1])
        np.testing.assert_array_equal(p['a'].mids[2],p['b'].mids[0])
        # Changing the edge identity itself must get caught.
        with self.assertRaises(ValueError):
            recut(s,['a','b'],rails)
        with self.assertRaises(ValueError):
            recut(s,['a','a'],rails)
        new = np.array(rails)
        new[1,:,2] *= .5
        self.assertEqual(set(recut(p,['a','b'],new)),set(p))

    def test_tip_and_scale(self):
        for f in (.001, 1., 37.):
            a = f*np.interp(np.arange(101),[0,20,50,80,100],[0,20,6,17,0])
            b = f*np.interp(np.arange(101),[0,20,50,80,100],[0,20,13,17,0])
            x = np.stack([a,a[::-1]])
            self.assertEqual(troughs(x,x,f)['issues'],0)
            self.assertEqual(troughs(x,np.stack([b,a[::-1]]),f)['issues'],1)
            y = x.copy()
            y[1,49] = np.nan
            self.assertEqual(troughs(x,y,f)['rows'][1]['status'],'missing')
            self.assertEqual(troughs(x,np.zeros_like(x),f)['issues'],2)

    def test_no_valley_across_gap(self):
        with self.assertRaises(ValueError):
            recess([[0,2],[1,np.nan],[2,2]],(0,0),(2,2),.1)
        with self.assertRaises(ValueError):
            recess([[0,2],[1,0],[2,2]],(0,1),(1,2),.1)


class Junction(unittest.TestCase):
    def test_foreground_and_background(self):
        from junction_depth import compare_depth
        r = compare_depth([0,0,0,0,np.nan],[0,1,-1,np.nan,0],.1)
        self.assertEqual([r[k] for k in ('lost','missed','ahead','filled')],[2,1,1,1])
        with self.assertRaises(ValueError):
            compare_depth([np.nan],[0],.1)

    def test_staggered_gap(self):
        import trimesh as tr
        from junction_depth import inspect
        src = tr.creation.box([3,3,.2])
        a,b = [tr.creation.box([1.45,3,.2]) for _ in range(2)]
        a.apply_translation([-.775,0,0])
        b.apply_translation([.775,0,0])
        win = dict(eye=[0,0,1],scan=[1,0,0],center=[0,0,0],
                   columns=6,samples=6,width=2,height=2)
        data,flags = inspect(src,[src,tr.util.concatenate([a,b])],
                             [dict(name='join',limit=.1,window=win)])
        self.assertIn('join',flags)
        self.assertEqual([s['results'][-1]['lost'] for s in data['join']['phases']],[0,5])

    def test_rotated_closed_face_and_mirror(self):
        import trimesh as tr
        from junction_depth import inspect
        box = tr.creation.box([3,3,.2])
        for side in (1,-1):
            win = dict(eye=[.1,0,side],scan=[1,0,0],center=[0,0,0],
                       columns=12,samples=23,width=1,height=1)
            report,flags = inspect(box,[box.copy()],[dict(name='panel',limit=1e-6,window=win)])
            self.assertFalse(flags)
            for field in report['panel']['phases']:
                self.assertEqual(field['results'][0]['mean_absolute'],0)
        with self.assertRaises(ValueError):
            recess([[0,1],[1,0],[2,1]],(0,0),(2,2),float('nan'))
