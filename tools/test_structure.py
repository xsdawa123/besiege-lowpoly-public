# Besiege LowPoly | Copyright (c) 2026 xsd
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import trimesh as tr
from structure import assign, check_row, ownership_errors, verify
from parts import write

class StructuralReview(unittest.TestCase):
    def setUp(self):
        self.tri = np.array([[[0,0,0],[2,0,0],[0,1,0]],[[0,1,0],[2,0,0],[0,1,1]]],float)
        self.row = dict(name='fin',components={'7':'base','9':'lip'},views=[0,2],
                        section=1,anchors={'root':[0,0],'tip':[1,2]},relation='free',
                        neighbour='',shape='folded',keep='point',prefixes=['A'],count=1)
        self.info = dict(views=[dict(src=3)]*3,cuts=[0,4],directions=[[1,0,0],[-1,0,0],[0,1,0]])

    def test_structure(self):
        def validate(**kw):
            check_row(dict(self.row,**kw),np.arange(2),np.array([7,9]),self.tri,self.info,{'fin'})
        validate()
        for change in [dict(section=0),dict(components={'7':'base'}),dict(views=[0,1]),
                       dict(shape=''),dict(keep='TODO'),dict(relation='step',neighbour='fin'),
                       dict(anchors={'base':[0,2],'tip':[1,0]}),dict(anchors={'a':[0,0],'b':[2,2]})]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(**change)

    def test_ownership(self):
        for keys in [[],['A_0','B_1'],['A_1','A_2']]:
            with self.assertRaises(ValueError):
                assign([self.row],keys)
        for scale in [.01,1,37]:
            for primitive in [tr.creation.icosphere(subdivisions=1),tr.creation.box()]:
                primitive.apply_scale(scale)
                def inspect():
                    return ownership_errors([self.row],{'A_1':primitive},self.tri*scale,np.zeros(2,int))
                self.assertFalse(inspect())
                primitive.apply_translation([-5*scale,0,0])
                self.assertTrue(inspect())

    def test_fused_repeated_features(self):
        from detail_review import choose
        index = {'group':np.array([0,0,0,1]), 'piece':np.array([9,9,9,10])}
        selected = choose(index, {'piece':[9], 'face':[1,3]})
        self.assertEqual(np.flatnonzero(selected).tolist(),[1])
        with self.assertRaises(ValueError):
            choose(index, {'face':[4]})

    def test_both_entry_points_before_import(self):
        from visual import draft
        from flow import iterate
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'input').mkdir()
            write(root/'input/input.json',dict(hash='same'))
            write(root/'layout.json',dict(obj_hash='same',modules=['forbidden']))
            (root/'forbidden.py').write_text('raise AssertionError("imported")')
            for fn in [draft,iterate]:
                with self.assertRaisesRegex(ValueError,'Missing structural'):
                    fn(root,root,root/'out',150)
                self.assertFalse((root/'out').exists())

if __name__=='__main__':
    unittest.main()
