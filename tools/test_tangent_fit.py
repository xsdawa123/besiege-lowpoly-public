# Besiege LowPoly | Copyright (c) 2026 xsd
from pathlib import Path
import tempfile
import unittest
import numpy as np
from test_skin_network import patch
from dataclasses import replace,asdict
from visual import seam
from tangent_fit import candidates
from surface_checkpoint import collect


class Boundary(unittest.TestCase):
    def setUp(self):
        p=patch(1)
        def bend(a):
            q=a.copy()
            q[:,2]+=.05*(q[:,0]-1)
            return q
        self.s={'a':patch(0),'b':replace(p,nodes=bend(p.nodes),mids=bend(p.mids))}
        self.edge=dict(a=['a',1,1],b=['b',3,1],design='shared',solve='group',tolerance=.002)

    def test_smooth(self):
        original=seam({k:dict(spec=asdict(v)) for k,v in self.s.items()},1,self.edge)
        s,r=candidates(self.s,[self.edge],{'a'},1,expand=False)
        self.assertIs(s['a'],self.s['a'])
        self.assertGreater(original['angle'],2)
        self.assertLess(r['joints'][0]['angle'],original['angle'])
        self.assertEqual(r['failed'],1)  # the movement bound prevents closing this locked case
        _,both=candidates(self.s,[self.edge],set(),1,expand=False)
        self.assertEqual(both['failed'],0)

    def test_scope(self):
        for e,lock in [(dict(self.edge,design='offset'),set()),(self.edge,{'a','b'})]:
            self.assertIs(candidates(self.s,[e],lock,1)[0],self.s)
        with self.assertRaises(ValueError):
            candidates(self.s,[dict(self.edge,b=['b',2,1])],set(),1)

    def test_collect(self):
        def bad():
            raise ValueError('diagnosis')
        with tempfile.TemporaryDirectory() as tmp:
            row=collect(dict(first=bad,second=lambda:({},['problem']),third=lambda:({},[])),Path(tmp))
            self.assertEqual([v['status'] for v in row.values()],['error','review','clear'])
            self.assertTrue((Path(tmp)/'second.json').is_file())

    def test_sharp_return_is_not_a_free_edge(self):
        from shared_edges import network,broken,propagate,unapproved
        before=self.s
        a=before['a']
        change=np.array([0.,.001,0.])
        after=dict(before,a=replace(a,nodes=a.nodes+change,mids=a.mids+change))
        self.assertEqual(len(network(before)),1)
        loss=broken(before,after)
        self.assertEqual(len(loss),1)
        self.assertTrue(unapproved(loss,{},'wrap'))
        self.assertFalse(unapproved(loss,dict(seams=[self.edge]),'wrap'))
        with self.assertRaises(ValueError):propagate(before,after,{'a'},set())
        repaired=propagate(before,after,{'a'},{'b'})
        self.assertFalse(broken(before,repaired))
        self.assertTrue(np.allclose(repaired['b'].mids[0],before['b'].mids[0]+change*.5))
        self.assertIs(repaired['a'],after['a'])

    def test_do_not_smooth_unlisted_return(self):
        from shared_edges import coupled,network
        import copy
        others={'a':patch(0),'b':patch(1),'c':patch(2),'d':patch(3)}
        seams=[self.edge,dict(self.edge,a=['c',1,1],b=['d',3,1],solve='other')]
        frozen=copy.deepcopy(seams)
        plan=coupled(others,seams)
        self.assertEqual(len(plan),2)
        self.assertEqual(len(network(others)),3)
        self.assertEqual(plan[0]['solve'],plan[1]['solve'])
        self.assertEqual(seams,frozen)
        gap=patch(2.000001)
        self.assertFalse(network({'b':patch(1),'c':gap}))
