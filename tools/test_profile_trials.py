# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from hybridfit.codec import sample, Spec
from profile_trials import Trial, fan


def plate(left,right):
    v=np.array([[left,0,0],[right,0,0],[right,1,0],[left,1,0]],float)
    return Spec(v,(v+np.roll(v,-1,axis=0))*.5,scale=[.001]*3,thickness=10)


class ProfileTrials(unittest.TestCase):
    def setUp(self):
        self.src=sample(plate(0.,2.))
        self.specs=dict(a=plate(0.,.985),b=plate(1.015,2.))
        self.geo={k:sample(v)for k,v in self.specs.items()}
        self.rows=[dict(frames=[[1.,y,.01,0,0,1,1,0,0,.11]for y in [.31,.5,.69]])]

    def test_fix_and_frozen_occluder(self):
        check=Trial(self.src,self.geo,['a'],self.rows)
        self.assertGreater(check.base['cuts'],0)
        out,log=check.propose(self.specs,1,{'a':{1:[.035]*3}},.045)
        self.assertEqual(set(out),{'a'})
        self.assertEqual(log['after']['cuts'],0)
        self.assertTrue(check.accept(log['after']))
        score=check.score({'a':sample(out['a'])})
        rebuilt=Trial(self.src,{'a':sample(out['a']),'b':self.geo['b']},['a','b'],self.rows)
        self.assertEqual(score['cuts'],rebuilt.base['cuts'])
        self.assertAlmostEqual(score['distance'],rebuilt.base['distance'],places=5)

    def test_wrong_direction_or_missing_owner(self):
        check=Trial(self.src,self.geo,['a'],self.rows)
        result,log=check.propose(self.specs,1,{'a':{1:[-.03]*3}},.05)
        self.assertFalse(result)
        self.assertEqual(log['gain'],0.)
        with self.assertRaises(ValueError):check.score({'b':self.geo['b']})

    def test_keep_design_slot(self):
        actual=tr.util.concatenate(list(self.geo.values()))
        with self.assertRaises(ValueError):Trial(actual,self.geo,['a'],self.rows)

    def test_malformed_and_locked(self):
        with self.assertRaises(ValueError):fan([dict(frames=[[1]*10])])
        with self.assertRaises(ValueError):Trial(self.src,self.geo,[],self.rows)
        check=Trial(self.src,self.geo,['a'],self.rows)
        with self.assertRaises(ValueError):check.propose(self.specs,1,{'a':{1:[np.nan]*3}},.1)
        result,log=check.propose(self.specs,1,{'a':{1:[.3]*3}},.004)
        self.assertFalse(result)

if __name__=='__main__':unittest.main()
