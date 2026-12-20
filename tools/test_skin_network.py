# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from dataclasses import replace
from skin_network import basis,registry,fit,seat_detail,protect_opening,wrap_edges
from hybridfit.codec import Spec,sample


def patch(x,z=0.):
    p=np.array([[x,0,z],[x+1,0,z],[x+1,1,z],[x,1,z]],float)
    return Spec(p,(p+np.roll(p,-1,axis=0))/2,scale=[.001]*3,thickness=10)


class Network(unittest.TestCase):
    def test_occluder_does_not_teach_the_back_wall(self):
        from skin_network import observations
        g={'front':sample(patch(0,.02))}
        src=tr.util.concatenate([sample(patch(0,.021)),sample(patch(2,.021))])
        groups=np.repeat([1,2],len(g['front'].faces))
        def trial(key):
            return observations(src,g,'test',52,.01,ownership=(groups,{'front':key}))
        good,visible=trial(1)
        wrong,other=trial(2)
        self.assertGreater(len(good),10)
        self.assertEqual(visible,other)
        self.assertEqual(len(wrong),0)
        with self.assertRaises(ValueError):trial(3)

    def test_interpolation(self):
        B=basis(10,8)
        self.assertTrue(np.allclose(B.sum(1),1))
        self.assertTrue(np.array_equal(B[[0,10,98,88,5,54,93,44]],np.eye(8)))

    def test_no_cross_joint(self):
        s={'a':patch(0),'b':patch(1),'c':patch(1)}
        labels={'a':'left','b':'left','c':'right'}
        slots,limit,blocked,_=registry(s,labels,{'a'})
        self.assertTrue(set(slots['b'])&blocked)
        self.assertFalse(set(slots['c'])&blocked)
        self.assertEqual(len(limit),21)
        g={k:sample(v)for k,v in s.items()}
        after,log=wrap_edges(s,g,labels,['a'],1)
        self.assertFalse(log['pairs'])

    def test_thick_support(self):
        parent=tr.creation.box([4,4,.4])
        s=patch(0,.24)
        q,msg=seat_detail(s,parent,[0,0,1],1,[.003]*4,.08)
        self.assertEqual(msg,'trial')
        self.assertTrue(np.allclose(q.nodes[:,2],.203))
        self.assertEqual(seat_detail(s,parent,[0,0,1],1,[.002]*4,.02)[1],'uncertain_support')

    def test_frozen_and_shared(self):
        src=tr.creation.box([2,1,.02]).apply_translation([1,.5,.012])
        s={'p':patch(0),'q':patch(1)}
        g={k:sample(v)for k,v in s.items()}
        updated,log=fit(src,s,g,{'p':'body','q':'body'},{'p'},1,pixels=100)
        self.assertIs(s['p'],updated['p'])
        self.assertTrue(np.array_equal(updated['p'].nodes[[1,2]],updated['q'].nodes[[0,3]]))
        self.assertTrue(np.allclose(updated['p'].mids[1],updated['q'].mids[3]))
        self.assertGreater(updated['q'].nodes[1,2],0)
        self.assertGreater(log['first_hits']['p'],0)

    def test_protected_aperture(self):
        initial={'a':patch(0,.15)}
        edits={'a':patch(0,.01)}
        revised,log=protect_opening([[.5,.5,0]],[[0,0,1]],.004,initial,edits,{'a'},1)
        self.assertGreater(len(log),1)
        self.assertGreater(revised['a'].nodes[0,2],.014)
        self.assertEqual(log[-1]['blocked'],0)

    def test_enclosed_probe(self):
        initial={'a':patch(0,.15)}
        revised,log=protect_opening([[.5,.5,0]],[[1,0,0]],.001,initial,{'a':patch(0)}, {'a'},1)
        self.assertEqual(log[0]['blocked'],1)
        self.assertIsNotNone(revised)

    def test_family_selection(self):
        from skin_network import select_families
        a=dict(source='a',model='m',views=[1],pixels=210,landmarks=[],
               lines=[dict(owners=['l','r'],kind='through',samples=3)])
        b=dict(a,lines=[dict(owners=['r'],kind='step',samples=15)])
        flow=dict(input_hashes=['','','m'],geometry_hash='a',risks=[],folds={},
                  cuts=dict(runs=[]),shading=dict(jumps=[]))
        groups=dict(l='both',r='both')
        choice,counts=select_families([(a,flow),(b,flow)],groups)
        self.assertEqual(choice['both'],1)
        from skin_network import coupled_rollback
        src=dict(l=1,r=1); donor=dict(l=2,r=2)
        mix,log=coupled_rollback(src,donor,groups,[(a,flow)],[(b,flow)])
        self.assertEqual(mix,donor)
        self.assertEqual(set(log),set(groups))
        with self.assertRaises(ValueError):
            coupled_rollback(src,donor,groups,[(b,flow)],[(a,flow)])
        self.assertEqual(counts[0]['both']['through'],3)
        with self.assertRaises(ValueError):
            select_families([(a,flow),(dict(b,views=[2]),flow)],groups)

if __name__=='__main__':
    unittest.main()
