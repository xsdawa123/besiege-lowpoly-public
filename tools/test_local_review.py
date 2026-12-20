# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import trimesh as tr
from parts import read,write,digest,scan
from types import SimpleNamespace
from hybridfit.codec import prism,entry,sample
from local_review import (scene,inspect_window,validate,atlas,stage,allocate,problems,
                          mapping,run,source)


def slab(x,y,z,dx,dy,dz):
    return tr.creation.box(extents=[dx,dy,dz]).apply_translation([x,y,z])


def fixture(kind,scale=1.,axis=None):
    meshes=[slab(i,0,0,1,3,.2) for i in (-1,1)]+[slab(0,i,0,1,1,.2) for i in (-1,1)]
    if kind!='through':
        z={'ridge':.4,'pocket':-.5,'flat':0,'remote':-3}[kind]
        meshes.append(slab(0,0,z,1,1,.2))
    mesh=tr.util.concatenate(meshes).apply_scale(scale)
    if axis is not None:mesh.apply_transform(axis)
    return scene(mesh.triangles,np.zeros(len(mesh.faces),int))


def window(eye=(0,0,1),scale=1.):
    return dict(center=[0,0,0],eye=list(eye),up=[0,1,0],rim=[scale,0,.1*scale],
                span=[2.7*scale,2.7*scale])


class Openings(unittest.TestCase):
    def test_ok(self):
        for kind in ['ridge','pocket','through']:
            for scale in [.01,1.,13.]:
                ref=fixture(kind,scale)
                for eye in [[0,0,1],[.17,.1,1]]:
                    self.assertFalse(inspect_window(ref,ref,window(eye,scale),kind,.04*scale,0)['failed'])

    def test_failure_modes(self):
        for ref,trial,key in [('pocket','through','leak'),('through','flat','filled'),
                              ('pocket','ridge','too_shallow'),('pocket','remote','too_deep')]:
            r=inspect_window(fixture(ref),fixture(trial),window(),ref,.04,0)
            self.assertTrue(r['failed'])
            self.assertGreater(r['counts'][key],0)

    def test_wrong_part_same_depth(self):
        a=fixture('pocket')
        b=(a[0],a[1],a[2]+1)
        self.assertTrue(inspect_window(a,b,window(),'pocket',.03,0,True)['failed'])

    def test_rotation(self):
        M=tr.transformations.rotation_matrix(.86,[1,2,3])
        w=window()
        for k in ['eye','up','rim']:w[k]=M[:3,:3]@w[k]
        a=fixture('pocket',axis=M)
        self.assertFalse(inspect_window(a,a,w,'pocket',.04,0)['failed'])
        self.assertTrue(inspect_window(a,fixture('flat',axis=M),w,'pocket',.04,0)['failed'])

    def test_invalid_source(self):
        with self.assertRaises(ValueError):inspect_window(fixture('flat'),None,window(),'pocket',.1,0)
        with self.assertRaises(ValueError):inspect_window(fixture('pocket'),None,window(),'through',.1,0)


class Local(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=self.root=Path(tmp.name)
        for folder in ['input','main','fine']:(root/folder).mkdir()
        self.sp=prism([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[0,0,.1],3)
        m=sample(self.sp,3)
        path=root/'input/mesh.npz'
        np.savez(path,v=m.vertices,f=m.faces,offsets=[0,len(m.faces)])
        scan(SimpleNamespace(out=root/'inventory',src=path,blind=False,angle=35))
        write(root/'plan.json',[dict(name='tile',select=dict(group=[0]))])
        _,ids,tri,pieces=source(root)
        f=dict(name='lip',kind='edge',trace=['a','b','c'],check=[0,0],
               profile_note='exposed outer corner',tolerance=.01,degrees=5)
        self.row=dict(name='tile',anchors={k:[0,i] for i,k in enumerate('abc')},
            features=[f],components={str(pieces[0]):'cover'},merge_reasons={},priority='structure',
            budget_basis='one rigid slab',isolation='back is planar',relation='free',count=1,prefixes=['tile'])
        self.ledger=[self.row]
        atlas(root,self.ledger,tri,ids)
        write(root/'study.lock.json',dict(profiles={'tile':[dict(name='lip',trace=tri[0].tolist(),
            check=tri[0].mean(0).tolist(),tolerance=.01,degrees=5)]}))
        for folder in ['main','fine']:
            write(root/folder/'protocol.json',dict(feature_units={'tile':{'lip':['tile_0']}},seams=[]))

    def test_inspect_reversed_cell_before_assembly(self):
        from local_review import panel_folds
        rec={'tile':entry(self.sp,'prism4',[])}
        m=sample(self.sp,3)
        self.assertFalse(panel_folds({'tile':m},rec))
        w,h=rec['tile']['grid']
        layers=m.vertices.reshape(2,h+1,w+1,3)
        layers[:,0,0]=2*layers[:,1,1]-layers[:,0,0]
        r=panel_folds({'tile':m},rec)
        self.assertGreater(r['tile']['count'],0)
        self.assertEqual(len(r['tile']['point']),3)

    def test_replay_and_rejection(self):
        validate(self.root,self.ledger)
        records={'tile_0':entry(self.sp,'prism4',[])}
        stage(self.root,self.ledger,records,3,self.root/'ok')
        self.assertEqual(read(self.root/'ok/local-review.json')['status'],'local_clear')
        bad=prism([[0,0,1],[1,0,1],[1,1,1],[0,1,1]],[0,0,.1],3)
        with self.assertRaisesRegex(ValueError,'Repair before assembly'):
            stage(self.root,self.ledger,{'tile_0':entry(bad,'prism4',[])},3,self.root/'bad')
        self.assertFalse((self.root/'bad/all.glb').exists())

    def test_context_before_local_clear(self):
        inv=self.root/'inventory/inventory.json'
        write(inv,dict(read(inv),feature_watch=1))
        moved=prism([[0,0,1],[1,0,1],[1,1,1],[0,1,1]],[0,0,.1],3)
        dest=self.root/'blocked'
        with self.assertRaisesRegex(ValueError,'Repair before assembly'):
            stage(self.root,self.ledger,{'tile_0':entry(moved,'prism4',[])},3,dest)
        result=read(dest/'local-review.json')
        self.assertEqual(result['scope'],'local_with_context')
        self.assertGreater(result['context_diagnostics']['deep'],0)
        self.assertTrue(read(dest/'context.json')['diagnostic_only'])
        self.assertFalse((dest/'all.glb').exists())
        stage(self.root,self.ledger,{'tile_0':entry(self.sp,'prism4',[])},3,self.root/'one','tile')
        self.assertFalse((self.root/'one/context.json').exists())

    def test_disconnected_and_untraced(self):
        self.row['anchors']['c']=[1,2]
        self.row['components']={'0':'main','1':'other','2':'trim'}
        self.row['relation']='opening'
        p=problems(self.row,[0,1],[0,1])
        for k in ['disconnected','untraced','negative-space']:self.assertIn(k,str(p))

    def test_partitions(self):
        from local_review import check_partitions
        for tag in ('main','fine'):
            write(self.root/tag/'plan.json',[dict(name=tag,select={'group':[0]})])
        with self.assertRaises(ValueError):check_partitions(self.root)
        write(self.root/'main/plan.json',[dict(name='skin',select={'face':[0,1,2,3]}),
                                           dict(name='rim',select={'face':list(range(4,12))})])
        check_partitions(self.root)

    def test_binding(self):
        write(self.root/'fine/protocol.json',dict(feature_units={}))
        with self.assertRaises(ValueError):mapping(self.root,self.ledger)

    def test_stale_image(self):
        (self.root/'profiles/0-0.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):validate(self.root,self.ledger)

    def test_budget(self):
        ledger=[self.row,dict(self.row,name='pin',priority='trim')]
        plan=allocate(ledger,13)
        self.assertEqual(sum(plan.values()),13)
        self.assertGreater(plan['tile'],plan['pin'])
        with self.assertRaises(ValueError):allocate(ledger,1)


class SingleSheet(unittest.TestCase):
    def test_explicit_exemption(self):
        from detail_review import coverage
        cfg=dict(regions=[dict(name='panel',primary=True,sections=[1])])
        units={'a':dict(region='panel')}
        self.assertIn('no measured junctions',coverage(cfg,units))
        cfg['not_applicable']={k:'single solid' for k in
                               ('probes','sweeps','seams','continuous_strips','wall_regions')}
        self.assertEqual(coverage(cfg,units),[])
        self.assertIn('no measured junctions',coverage(cfg,dict(units,b=units['a'])))

    def test_no_junction(self):
        from rim_visibility import joins
        evidence=dict(before={'panel_count':1},after={'panel_count':1})
        self.assertEqual(joins(evidence,{}),{})
        evidence['before']['panel_count']=2
        with self.assertRaises(ValueError):joins(evidence,{})
