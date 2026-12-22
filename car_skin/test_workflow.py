"""Offline regression checks. Runs from a clean repository without a template BSG."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from example import coupe
from coach import Car, fit_pane
from loft import measure, build
from skin import publish, read_bsg
from audit import audit
from survey import read_obj, split, section, offsets, boundary
from preview import read_mesh, draw

class Workflow(unittest.TestCase):
    def test_save(self):
        c=coupe()
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'run.bsg'
            with self.assertRaises(ValueError):
                c.save(file,54)
            self.assertFalse(file.exists())
            r=c.save(file,55)
            self.assertEqual((r['parts'], r['groups']['windows'], r['groups']['wheels']),(55,3,4))
            self.assertLess(r['max_drift'],1e-4)
            with self.assertRaises(FileExistsError):
                c.save(file,55)
            checks=audit(file,55)
            self.assertEqual(checks['normal_suspects'],[])
            self.assertEqual(checks['components'],1)
            im,z,_=draw(read_mesh(file),'side',360,160)
            self.assertGreater(np.isfinite(z).sum(),9000)
            pane=boundary(list(read_bsg(file))[0][1],2.)
            self.assertLess(abs(offsets(pane,pane)).max(),.001)
            v,bows=fit_pane(pane,c.parts['windshield'][2],
                           c.build()['windshield'][3]*500,steps=1)
            self.assertEqual(v.shape,(4,3))
            self.assertEqual(len(bows),4)

    def test_import_and_rebuild(self):
        sample="""o body
v -1 0 2
v 1 0 2
v 1 1 2
v -1 1 2
v -1 0 -2
v 1 0 -2
v 1 1 -2
v -1 1 -2
g panel
usemtl paint
f 1 2 3 4
f 1 5 6 2
f 3 7 8 4
f 1 4 8 5
f 2 6 7 3
f -1 -2 -3 -4
"""
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'model.obj'
            p.write_text(sample, encoding='utf-8')
            v,g=read_obj(p,'+Z','+Y')
            self.assertEqual(v[0].tolist(),[-1000,0,-2000])
            islands=list(split(v,g))
            self.assertEqual(len(islands),1)
            self.assertEqual(len(islands[0][2]),0)
            tri=v[np.vstack(list(g.values()))]
            self.assertEqual(len(section(tri,2,0)),8)
            rows=measure(tri,4)
            c=build(dict(scale=2,rows=rows))
            r=c.save(p.with_suffix('.bsg'),60)
            self.assertEqual(r['parts'],51)
            self.assertFalse(any(name.startswith('floor') for name in c.parts))
            closed=build(dict(scale=2,rows=rows,close_floor=True))
            self.assertEqual(len(closed.parts)+1,54)
            self.assertTrue(r['dimensions'][0]>r['dimensions'][2])

    def test_bad_edges(self):
        c=Car()
        for i in range(3):
            c.panel(str(i),[[0,0,0],[0,10,0],[20,0,80+i*100]])
        with self.assertRaisesRegex(ValueError,'three skins'):
            publish(c.build(),'bad.bsg',12)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            c.panel('1',np.eye(3))
        p=Car()
        p.panel('a',np.eye(3),bows={0:[1,1,1]})
        with self.assertRaisesRegex(ValueError,'different midpoints'):
            p.panel('b',np.eye(3),bows={0:[1,1,0]})

if __name__=='__main__':
    unittest.main(verbosity=2)
