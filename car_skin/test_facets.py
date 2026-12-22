"""No car files or history needed. Run from a clean checkout."""
import unittest
import numpy as np
from facet_review import point,pointed,lost_point,sweep,neighbours,split_runs,compare_edges,centre_runs

class Cases(unittest.TestCase):
    def test_same_outline_endpoints_distinct_tip(self):
        x=np.arange(-500,501)
        def sample(z):return point(z,np.where(x<0,11,12),1000)
        sharp=sample(2500-.25*abs(x))
        round_tip=sample(2500-.25*x*x/350)
        self.assertTrue(pointed(sharp,1000))
        self.assertTrue(lost_point(sharp,round_tip,1000))
        self.assertTrue(lost_point(sharp,sample(2500-.25*np.maximum(0,x)),1000))
        self.assertFalse(lost_point(sharp,sharp,1000))
        self.assertFalse(lost_point(round_tip,round_tip,1000))
        self.assertIsNone(lost_point(sharp,None,1000))
    def test_exclude_spoiler_and_missing_paint(self):
        z=np.array([[14,14],[7.,8.],[11,11]])
        y=np.array([[.10,.10],[.33,.33],[.43,.43]])
        ids=np.array([[0,0],[1,-1],[2,2]])
        d,k=sweep(y,z,ids,ids!=2,(.3,.48))
        self.assertEqual(k.tolist(),[1,-1])
        self.assertEqual(d[0],7)
        self.assertFalse(np.isfinite(d[1]))
    def test_two_sided_tail_seam(self):
        a=np.array([[0.,1.,-300.],[10.,2.,0.]])
        b=np.array([[10.,2.,0.],[0.,1.,300.]])
        found=centre_runs([(0,a),(1,b),(2,b),(3,b+[0,2,0])],[True,True,False,True],1000)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0][0],(0,1))
        self.assertEqual(found[0][1].shape,(3,3))
        self.assertEqual(len(centre_runs([(0,found[0][1])],[True],1000)),1)

    def test_curved_joint(self):
        x=np.linspace(-1,1,33)
        a=np.column_stack([x*0,10+x**2,x])
        b=a.copy()
        self.assertEqual(max(compare_edges(a,b)[0]),0)
        b[:,1]-=2*(1-x**2)
        self.assertAlmostEqual(max(compare_edges(a,b)[1]),2)
        self.assertIsNone(compare_edges(a,b+[0,0,4]))
    def test_one_opening(self):
        a=np.array([[0,0,0],[0,0,1],[0,0,2]])
        self.assertTrue(neighbours([a],[a[::-1]],.01))
        self.assertFalse(neighbours([a],[a+[0,0,2]],.01))
        mask=np.zeros((30,50),bool)
        mask[5:25,9:36]=True
        self.assertEqual(split_runs(mask),0)
        mask[5:12,15:19]=False
        self.assertEqual(split_runs(mask),7)

if __name__=='__main__':
    unittest.main()
