import unittest
from pathlib import Path
import tempfile, json
import numpy as np,trimesh as tr
from geometry import Scene
from .tracks import segments,verify
from .auto import choose
class Tracks(unittest.TestCase):
    def test_automatic_closed_belt(self):
        with self.assertRaises(ValueError):choose(tr.creation.annulus(.65,1,.33,sections=32))
    def test_locked(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);a=d/'input';a.mkdir()
            np.savez(a/'mesh.npz',v=np.eye(3),f=[[0,1,2]],offsets=[0,1])
            (a/'input.json').write_text('{"groups":["tread_r"]}')
            s=Scene(a);s.section='Rtrack'
            with self.assertRaises(ValueError):s.auto(tr.creation.box())
            with self.assertRaises(ValueError):s.cyl([0,0,0],[0,1,0],.1)
            for part in segments([[-3,0],[3,0],[4,1],[3,2],[-3,2],[-4,1]],.08):
                s.profile(-1,-.5,part)
            g=dict(zip(map(str,range(6)),s.items))
            rows=[dict(name='r',units=list(g))]
            f=d/'units.json';f.write_text(json.dumps([dict(a,node=k) for k,a in zip(g,s.labels)]))
            run=lambda:verify(d,rows,np.array([0]),g,d/'all.glb')
            (d/'track-baseline.json').write_text(json.dumps(run()))
            self.assertEqual(len(run()['0']),6)
            rows[0]['units'].pop()
            with self.assertRaises(ValueError):run()
            rows[0]['units'].append('5')
            g['0'].apply_translation([.001,0,0])
            with self.assertRaises(ValueError):run()
if __name__=='__main__':unittest.main()
