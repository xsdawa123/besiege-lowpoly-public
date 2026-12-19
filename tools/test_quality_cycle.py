# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import tempfile
from pathlib import Path
import numpy as np
import trimesh as tr
from parts import write, digest
from feature_contract import check_features, measure, missing, OPTIONAL, study
from quality_cycle import inspect_design, reasons, require_pass, protected
from test_skin_network import patch
from hybridfit.codec import entry


class Study(unittest.TestCase):
    def setUp(self):
        self.tri = np.array([[[0,0,0],[1,0,0],[1,1,0]]],float)
        self.cuts = dict(cut0=np.array([[[.5,0,0],[.5,.5,0]]]),face0=np.array([0]))
        self.row = dict(name='lobe',anchors={'base':[0,0],'bend':[0,1],'tip':[0,2]},
                        views=[1,4],section=0,view_notes={'1':'outer wing','4':'base seam'},
                        features=[dict(name='return',check=[0,0],trace=['base','bend','tip'],
                                       tolerance=.01,degrees=2,basis='one percent of length',
                                       construction='flat plate')], count=0,prefixes=[])

    def profiles(self):
        return check_features(self.row,np.array([0]),self.tri,self.cuts)

    def test_only_extrema(self):
        self.row['features'][0]['trace']=['base','tip']
        self.assertRaises(ValueError,self.profiles)

    def test_long_axis(self):
        self.tri[0,2] = [1.5,0,0]
        self.assertRaises(ValueError,self.profiles)

    def test_wrong_station(self):
        self.cuts['face0'][0]=2
        self.assertRaises(ValueError,self.profiles)

    def test_duplicate_notes(self):
        self.row['view_notes']['1']='base seam'
        self.assertRaises(ValueError,self.profiles)

    def test_withheld(self):
        triangle = tr.Trimesh(self.tri[0],[[0,1,2]],process=False)
        self.assertFalse(measure(triangle,self.profiles())[0]['failed'])
        # The three corners match, but material was removed at the withheld point.
        corners = tr.util.concatenate([tr.creation.box(extents=[.01]*3).apply_translation(p)
                                        for p in self.tri[0]])
        result = measure(corners,self.profiles())[0]
        self.assertLess(max(result['distances']),.01)
        self.assertGreater(result['withheld'],.1)
        self.assertTrue(result['failed'])

    def test_repeated_member_still_needs_own_geometry(self):
        import copy
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            src=root/'source'
            src.mkdir()
            write(src/'manifest.json',{})
            write(src/'review.json',{})
            np.savez(src/'sections.npz',cut0=np.concatenate([self.cuts['cut0'],self.cuts['cut0']+3]),
                     face0=np.arange(2))
            repeat=copy.deepcopy(self.row)
            repeat['name']='second'
            args=(root,[self.row,repeat],np.arange(2),np.concatenate([self.tri,self.tri+3]))
            with self.assertRaisesRegex(ValueError,'Duplicate view notes'):
                study(*args,True)
            repeat['repeat_of']='lobe'
            with self.assertRaisesRegex(ValueError,'invalid withheld section'):
                study(*args,True)
            repeat['features'][0]['check']=[0,1]
            repeat['anchors']={k:[1,b] for k,(_,b) in repeat['anchors'].items()}
            study(*args,True)

    def test_no_retroactive_observations(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            src=root/'source'
            src.mkdir()
            np.savez(src/'sections.npz',**self.cuts)
            write(src/'manifest.json',{})
            write(src/'review.json',{})
            args=(root,[self.row],np.zeros(1,int),self.tri)
            study(*args,True)
            self.row.update(count=1,prefixes=['wing'])
            study(*args,False)
            self.assertRaises(ValueError,study,*args,True)
            self.row['features'][0]['tolerance']=.1
            self.assertRaises(ValueError,study,*args,False)


class Review(unittest.TestCase):
    def test_common_edge(self):
        seam=dict(a=['left',1,1],b=['right',3,1],design='shared',solve='same')
        records={k:entry(patch(i),'curve',[k]) for i,k in enumerate(('left','right'))}
        groups,islands,issues=inspect_design(records,dict(seams=[seam]))
        self.assertEqual(len(groups),1)
        self.assertEqual(set(islands),set(records))
        self.assertFalse(issues)
        records['right']=entry(patch(1.001),'curve',['right'])
        _,islands,issues=inspect_design(records,dict(seams=[seam]))
        self.assertFalse(islands)
        self.assertTrue(issues)
        self.assertRaises(ValueError,inspect_design,records,dict(seams=[seam,seam]))

    def test_no_global_compensation(self):
        cfg=dict(not_applicable={k:'isolated fixture' for k in OPTIONAL})
        report=dict(flags=[],status='checked',surface=dict(status='no_trigger'),
                    regions=dict(all=dict(iou=1,views=[1]),edge=dict(iou=.96,views=[1])))
        self.assertFalse(reasons(report,cfg))
        report['regions']['edge']['iou']=.8
        self.assertTrue(reasons(report,cfg))
        report['regions']['edge']['iou']=1
        report['surface']['status']='hold_surface'
        self.assertTrue(reasons(report,cfg))
        report['surface']['status']='no_trigger'
        report['direction_losses']=[1]
        self.assertTrue(reasons(report,cfg))
        self.assertIn('wall_regions', missing({}))

    def test_stale_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=root/'m'
            m.mkdir()
            for name in ('skins.json','skins.blocks.xml','all.glb'):
                (m/name).write_bytes(b'test')
            write(root/'structure.lock.json',{})
            write(root/'q.json',dict(status='checked'))
            write(root/'cycle.json',dict(approved='m',frozen=protected(root,m),
                                         decision='q.json',decision_hash=digest(root/'q.json')))
            require_pass(root,m)
            (m/'all.glb').write_bytes(b'new')
            self.assertRaises(ValueError,require_pass,root,m)
