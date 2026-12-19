# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import unittest
import tempfile
import numpy as np
import trimesh as tr
from hybridfit.codec import entry, prism, write_records, load, dump
from residual import readback, report

class SurfaceCheck(unittest.TestCase):
    def test_real_grid_and_changed_record(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            q=np.array([[0,0,0],[2,0,0],[2,1,0],[0,1,0]])
            for scale in (1.,3.25):
                spec=prism(q,[.1,0,.3],scale)
                write_records(folder,{'a':entry(spec,'prism4',['a'])},scale)
                meshes,names=readback(folder)
                self.assertEqual(names,['a'])
                self.assertAlmostEqual(meshes[0].volume,.6,places=5)
            saved=load(folder/'skins.json')
            saved['records']['a']['spec']['nodes'][0][0]+=.2
            dump(folder/'skins.json',saved)
            with self.assertRaises(ValueError):readback(folder)

    def test_rediscover_deformed_surface(self):
        # A small raised lid can change without moving the body's outline.
        for scale,angle in [(1.,0.),(2.8,.71)]:
            plate=tr.creation.box([3,1.6,.3])
            lid=tr.creation.box([1,.7,.3]).apply_translation([.36,0,.29])
            source=tr.util.concatenate([plate,lid])
            ids=np.repeat([0,1], [len(plate.faces),len(lid.faces)])
            dst=tr.util.concatenate([plate,lid.copy().apply_translation([0,0,-.11])])
            rot=tr.transformations.rotation_matrix(angle,[1,-1,2])
            for mesh in (source,dst):mesh.apply_scale(scale).apply_transform(rot)
            def measure(obj):
                return report(source,obj,ids,['base','lid'],ids,['B','L'],74,'synthetic')
            eq=measure(source)
            self.assertLess(eq['mean'],1e-7*scale)
            changed=measure(dst)
            self.assertEqual(changed['parts'][0]['name'],'lid')
            self.assertEqual(changed['skins'][0]['name'],'L')
            self.assertGreater(changed['parts'][0]['p95']/scale,.07)
            self.assertEqual(changed['hot'][0]['unit'],'L')

if __name__=='__main__':unittest.main()
