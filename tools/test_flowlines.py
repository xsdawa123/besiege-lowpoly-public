# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from flowlines import screen, replay, orientation
from hybridfit.codec import prism, sample, checked


def roof(tilt, scale, rotation):
    pieces, records = {}, {}
    for i,s in enumerate((-1,1)):
        # A deliberate unlabelled joint, no camera list or supplied edge pair.
        spec=prism([(0,0,-1),(s,-tilt,-1),(s,-tilt,1),(0,0,1)],(0,-.12,0),2.5)
        grid=checked(spec)
        mesh=sample(spec,2.5).apply_scale(scale).apply_transform(rotation)
        pieces[str(i)]=mesh
        records[str(i)]={'grid':[grid.width,grid.height]}
    return tr.util.concatenate(list(pieces.values())),pieces,records


class SurfaceScreen(unittest.TestCase):
    def test_unspecified_join(self):
        for scale,angle in [(.05,0),(31.,1.1)]:
            mat=tr.transformations.rotation_matrix(angle,[.3,.2,-.9])
            mat[:3,3]=[2,-3,1]
            smooth,_,_=roof(0.,scale,mat)
            folded,parts,records=roof(.33,scale,mat)
            report=screen(smooth,folded,parts,records)
            self.assertEqual(set(report['coverage']),set(parts))
            self.assertTrue(any(x['boundary'] and x['excess_deg']>25 for x in report['risks']))
            self.assertTrue(all(v['status']=='below_trigger' for v in replay(report,smooth)))
            self.assertTrue(any(v['status']=='persistent' for v in replay(report,folded)))
            away=smooth.copy().apply_translation([scale*15]*3)
            self.assertTrue(all(v['status']=='unverified' for v in replay(report,away)))
            original=screen(folded,folded,parts,records)
            self.assertEqual(original['risks'],[])
            self.assertEqual(original['shading']['jumps'],[])

    def test_split_shading_and_interruption(self):
        smooth,_,_=roof(0.,1.,np.eye(4))
        # 10.3 degrees between normals, below the legacy 12 degree trigger.
        folded,parts,records=roof(.09,1.,np.eye(4))
        result=screen(smooth,folded,parts,records)
        self.assertFalse(result['risks'])
        self.assertTrue(result['shading']['jumps'])
        self.assertFalse(screen(smooth,smooth,*roof(0.,1.,np.eye(4))[1:])['shading']['jumps'])
        self.assertFalse(screen(folded,folded,parts,records)['shading']['interruptions'])
        # Opening through an otherwise flat sheet, masked by the old locality filter.
        _,parts,records=roof(0.,1.,np.eye(4))
        parts['1'].apply_translation([.22,0.,0.])
        gap=tr.util.concatenate(list(parts.values()))
        self.assertTrue(screen(smooth,gap,parts,records)['shading']['interruptions'])
        self.assertFalse(screen(gap,gap,parts,records)['shading']['interruptions'])

    def test_within_one_sheet(self):
        flat=prism([(-1,0,-1),(1,0,-1),(1,0,1),(-1,0,1)],(0,-.2,0),2.5)
        # Force subdivision in the 73 codec, then place vertices on the
        # analytic plane before introducing a single internal fold.
        flat.mids[0,1]+=.08
        base=sample(flat,2.5)
        base.vertices[:,1]=np.where(base.vertices[:,1]>-.1,0.,-.2)
        folded=base.copy()
        w,h=checked(flat).width,checked(flat).height
        self.assertGreater(w,1)
        x=folded.vertices[:,0]
        folded.vertices[:,1]-=.4*np.abs(x-x[w//2])
        result=screen(base,folded,{'a':folded},{'a':{'grid':[w,h]}})
        self.assertIsNone(orientation(base,[w,h]))
        broken=base.copy()
        k=1+w//2
        mate=k+len(base.vertices)//2
        broken.vertices[[k,mate]]=base.vertices[[mate,k]]
        self.assertGreater(orientation(broken,[w,h])['count'],0)
        self.assertTrue(any(not risk['boundary'] for risk in result['risks']))
