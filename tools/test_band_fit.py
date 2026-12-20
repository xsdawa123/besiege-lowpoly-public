# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from relief_sections import score,match,review,events
from band_fit import profiles,trial_gain,cost


class Surfaces(unittest.TestCase):
    def test_inverted_and_collapsed(self):
        self.assertEqual(match([(1,1),(4,1)],[(3,1)],3),(1,0,1))
        self.assertEqual(match([(1,1)],[(1,-1)],2),(1,1,0))
        a=np.zeros((1,65))
        a[:,25:55]=.3
        self.assertEqual(score(a,a,.01)['missing'],0)
        self.assertEqual(score(a,np.zeros_like(a),.01)['missing'],2)
        b=a.copy()
        b[:,32:38]=np.nan
        self.assertEqual(score(b,a,.01)['filled'],6)
        self.assertEqual(score(a,b,.01)['extra'],2)
        self.assertEqual(events(np.array([0.,.1,.3,.3]),.02),[(1,1)])

    def test_rotated_step(self):
        box=tr.creation.box([1,1,.1])
        extrude=tr.creation.box([.35,.65,.25])
        for angle in (0,.6):
            r=tr.transformations.rotation_matrix(angle,[.1,1,.5])
            panel=box.copy().apply_transform(r)
            src=tr.util.concatenate([panel,extrude.copy().apply_transform(r)])
            w=dict(name='m',window=dict(eye=r[:3,2],scan=r[:3,0],center=[0,0,0],width=.8,height=.5,samples=256))
            same,errors=review(src,src,[w],{'base':src})
            self.assertFalse(errors)
            data,errors=review(src,panel,[w],{'base':src})
            self.assertIn('missing',errors['m'])
            self.assertEqual(data['m']['results'][1]['missing'],82)

    def test_complete_strip(self):
        grid,v,n,x,r=profiles([dict(point=[0,0,0],normal=[0,0,1],across=[1,0,0],radius=.5)])
        self.assertEqual(grid.shape,(3,65,3))
        ref=np.zeros((3,65,4));ref[:,:,2]=1.
        a=ref.copy();a[:,30:38,:3]=[1,0,0]
        evaluate=lambda b:cost(ref,b,n,x,r)
        self.assertGreater(trial_gain(evaluate(a),evaluate(ref))[0],0)
        b=ref.copy();b[2,6:23,:3]=[1,0,0]
        self.assertIsNone(trial_gain(evaluate(a),evaluate(b)))
        b[2,6:23,:3]=np.nan
        self.assertIsNone(trial_gain(evaluate(a),evaluate(b)))
        self.assertIsNone(trial_gain(cost(a,ref,n,x,r),cost(a,a,n,x,r)))

    def test_auto_views(self):
        from part_relief import windows
        m=tr.creation.box([2,1,.05])
        w=list(windows(m))
        self.assertEqual(len(w),4)
        self.assertAlmostEqual(abs(w[0]['window']['eye'][2]),1)
        for row in w:
            self.assertAlmostEqual(np.dot(row['window']['scan'],row['window']['eye']),0)
        self.assertEqual(len(set(row['name'] for row in w)),4)
