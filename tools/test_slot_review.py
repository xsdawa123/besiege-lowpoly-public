# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
from unittest.mock import patch as mock
import numpy as np
import trimesh as tr
from slot_review import compare_slots, step_profile
from skin_network import border_pairs, fit
from test_skin_network import patch
from hybridfit.codec import sample


class Review(unittest.TestCase):
    def test_merged_and_reversed(self):
        a=np.array([0,1,1,0,1,0],bool)
        b=np.array([0,1,1,1,1,0],bool)
        c=np.ones_like(a)
        for order in (slice(None), slice(None,None,-1)):
            r=compare_slots(a[order],b[order],c,c,.25)
            self.assertEqual((len(r['missing']),r['new_void']),(1,1))
            self.assertEqual(r['pairs'][0]['width_delta'],.5)

    def test_same_count_shift_and_blocked(self):
        a=np.array([0,1,0,0],bool)
        b=np.roll(a,1)
        c=np.ones_like(a)
        self.assertEqual(compare_slots(a,b,c,c,1)['extra'],[0])
        self.assertEqual(compare_slots(a,a,c,~a,1)['backing_changed'],1)
        self.assertEqual(compare_slots(a,~c,c,c,1)['missing'],[0])
        self.assertTrue(compare_slots(~a,a,c,c,1)['clipped'])
        with self.assertRaises(ValueError):
            compare_slots(a,a,a,a,1)

    def test_steps(self):
        self.assertEqual(step_profile([9,5,1,np.nan,21,29],.2,3),
                         [dict(position=.2,rise=-8.),dict(position=.9,rise=8.)])

    def test_border_distance(self):
        m=np.full((7,9),-1)
        m[2:5,2:5]=1
        a,b=border_pairs(m,m,m.shape,.1,.2)
        self.assertEqual(len(a),8)
        np.testing.assert_array_equal(a,b)
        for n in (m*0-1,np.roll(m,4,axis=1)):
            self.assertEqual(len(border_pairs(m,n,m.shape,.1,.05)[0]),0)

    def test_bad_sheet_stops_at_shared_edge(self):
        src=tr.creation.box([2,1,.02]).apply_translation([1,.5,.012])
        s={'p':patch(0),'q':patch(1)}
        g={k:sample(v) for k,v in s.items()}
        with mock('skin_network.orientation',side_effect=lambda m,shape:m.centroid[0]<1):
            v,r=fit(src,s,g,{'p':'a','q':'a'},set(),1,pixels=100,outline_weight=1.)
        self.assertEqual(r['rejected'],['p'])
        self.assertIs(v['p'],s['p'])
        self.assertGreater(r['contour_constraints'],0)
        self.assertGreater(v['q'].nodes[1,2],0)
        np.testing.assert_array_equal(v['q'].nodes[[0,3]],s['p'].nodes[[1,2]])
