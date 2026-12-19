# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr

from test_flowlines import roof
from flowlines import screen
from seam_profiles import replay_profiles


def join(parts):
    return tr.util.concatenate(list(parts.values()))


class CutProfileTest(unittest.TestCase):
    def test_thin_slot_and_replay(self):
        for size, angle in [(.025,.7),(22.,1.9)]:
            mat = tr.transformations.rotation_matrix(angle,[1.,2.,-1.])
            mat[:3,3] = [1.,-2.,3.]
            original,parts,records = roof(0.,size,mat)
            self.assertFalse(screen(original,original,parts,records)['cuts']['runs'])
            parts['1'].apply_translation(.002*size*mat[:3,0])
            gap = join(parts)
            scan = screen(original,gap,parts,records)
            cuts = scan['cuts']
            self.assertEqual(cuts['priority_pairs'],1)
            row = cuts['runs'][0]
            self.assertEqual(row['kind'],'miss')
            self.assertAlmostEqual(row['outer_distance']/size,.002,places=5)
            lo,hi = row['width_bounds']/size
            self.assertLessEqual(lo,.002)
            self.assertGreaterEqual(hi,.002)
            self.assertFalse(screen(gap,gap,parts,records)['cuts']['runs'])
            before = replay_profiles(scan,gap)
            self.assertTrue(any(x['persistent'] for x in before['runs']))
            self.assertEqual(replay_profiles(scan,original)['status'],'below_trigger')
            moved = original.copy().apply_translation([20*size]*3)
            self.assertTrue(all(x['unverified'] for x in replay_profiles(scan,moved)['runs']))

    def test_hidden_backing_and_real_opening(self):
        src,parts,records = roof(0.,1.,np.eye(4))
        parts['1'].apply_translation([.004,0.,0.])
        parts['inner'] = tr.creation.box([2.,.05,2.]).apply_translation([0.,-.13,0.])
        # No sampled grid on the backing. It must still participate in first hits.
        records['inner'] = {'grid':[3,3]}
        dst = join(parts)
        cuts = screen(src,dst,parts,records)['cuts']
        self.assertTrue(any(x['hit']=='inner' and x['priority'] for x in cuts['runs']))
        self.assertFalse(screen(dst,dst,parts,records)['cuts']['runs'])

    def test_real_crease_step_and_legacy(self):
        ref,parts,records = roof(.35,1.,np.eye(4))
        self.assertFalse(screen(ref,ref,parts,records)['cuts']['runs'])
        src,parts,records = roof(0.,1.,np.eye(4))
        parts['1'].apply_translation([0.,-.021,0.])
        self.assertFalse(screen(src,join(parts),parts,records)['cuts']['runs'])
        self.assertEqual(replay_profiles({},ref)['status'],'unverified')

    def test_split_neighbor_on_bent_surface(self):
        # Split only one side. Vary the width along the edge.
        from hybridfit.codec import prism, sample, checked
        parts, records = {}, {}
        for key,x0,x1,z0,z1 in [('a',-1,0,-1,1),('b',0,1,-1,0),('c',0,1,0,1)]:
            spec=prism([(x0,0,z0),(x1,0,z0),(x1,0,z1),(x0,0,z1)],(0,-.12,0),2.5)
            # Bow both long edges so the ID73 sampler tessellates the patch.
            spec.nodes[:,1] += .24*(spec.nodes[:,2]/2.5)**2
            spec.mids[:] = (spec.nodes+np.roll(spec.nodes,-1,axis=0))*.5
            spec.mids[[1,3],1] -= .06*(z1-z0)**2
            grid=checked(spec)
            parts[key]=sample(spec,2.5)
            records[key]={'grid':[grid.width,grid.height]}

        src=join(parts)
        self.assertFalse(screen(src,src,parts,records)['cuts']['runs'])
        parts['c'].vertices[:,0] += .008*parts['c'].vertices[:,2]
        report=screen(src,join(parts),parts,records)
        rows=report['cuts']['runs']
        self.assertEqual({frozenset(x['parts']) for x in rows if x['priority']},{frozenset(('a','c'))})
        self.assertEqual(replay_profiles(report,src)['status'],'below_trigger')
