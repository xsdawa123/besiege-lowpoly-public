# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import trimesh as tr
import ingest
from parts import scan, partition, write
from detail_review import check, shell_checks, coverage, local_checks
from visual import emit, visible
from hybridfit.codec import prism, load
from save_review import read_save
from rolling import wheels


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)

    def test_material_order_and_short_islands(self):
        obj = self.p/'mesh.obj'
        obj.write_text("""v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 2 0
v 0 .01 0
v 0 .02 0
v .01 .02 0
g shell
usemtl surface
f 1 2 3 4
g inner
usemtl thin
f 4 3 5
g shell
f -3 -2 -1 # tiny separate piece
""")
        path=self.p/'mesh.zip'
        with ZipFile(path,'w') as z:
            z.write(obj,'sub/model.obj')
        v,f,g,h,material,names=ingest.load(path,True)
        self.assertEqual(ingest.load(obj)[3],h)
        self.assertEqual(material.tolist(),[0,0,1,1])
        src=self.p/'mesh.npz'
        np.savez(src,v=v,f=f,offsets=[0,3,4],material=material,materials=names)
        scan(SimpleNamespace(out=self.p,src=src,angle=15,blind=False))
        details = load(self.p/'details.json')
        self.assertEqual(len(details['pieces']),3)
        write(self.p/'plan.json',[dict(name='trim',select={'material':[1]}),
                                  dict(name='body',select={'piece':[0]})])
        self.assertEqual(partition(self.p,self.p/'plan.json')[1].tolist(),[1,1,0,0])

    def test_hash_inside_obj_names_is_not_a_comment(self):
        src=self.p/'tagged.obj'
        src.write_text("""# header
v 0 0 0
v 1 0 0
v 0 1 0
o shell#outer
usemtl skin#1 # outside
f 1 2 3 # first
g shell#inner\t# inside
usemtl skin#2
f 3 2 1
""")
        _,faces,groups,_,material,names=ingest.load(src,True)
        self.assertEqual(list(groups),['shell#outer','shell#inner'])
        self.assertEqual(names,['skin#1','skin#2'])
        self.assertEqual(material.tolist(),[0,1])
        self.assertEqual(faces.tolist(),[[0,1,2],[2,1,0]])

    def test_first_hit_and_unseen(self):
        patch = tr.creation.box([.12,.02,.14])
        small = tr.creation.box([.005,.005,.005]).apply_translation([.2,0,0])
        geom = {'trim_a':patch,'trim_b':small}
        src = tr.util.concatenate(list(geom.values()))
        m = dict(group=np.zeros(24),piece=np.repeat([0,1],12))
        cfg = dict(workflow=6,detail_checks=[dict(name='thin',prefixes=['trim'],
                   select={'group':[0]},tolerance=.001)])
        self.assertEqual(check(src,geom,m,cfg,'a')['issues'],[])
        # Same shape and silhouette, wrong owner over the small piece.
        bad={'trim_a':patch,'cover_b':small}
        self.assertEqual(check(src,bad,m,cfg,'a')['issues'],['detail:thin:1'])
        self.assertIn('detail:thin:1',check(src,{'trim_a':patch},m,cfg,'r')['issues'])
        cfg['detail_checks'][0]['select']={'piece':[0]}
        self.assertIn('unregistered material pieces',check(src,geom,m,cfg,'a')['issues'])
        cfg['detail_notes']=[dict(name='tiny',select={'piece':[1]},reason='internal')]
        self.assertFalse(check(src,geom,m,cfg,'a')['issues'])
        hidden=tr.util.concatenate([patch,tr.creation.box([1,1,1])])
        self.assertIn('unseen:thin:0',check(hidden,geom,m,cfg,'a')['issues'])
        cfg['detail_checks'][0]['eyes']=[[1,0,0],[-1,0,0]]
        with self.assertRaises(ValueError):
            check(src,geom,m,cfg,'a')

    def test_local_loss_even_above_threshold(self):
        src=tr.creation.box([1,1,1])
        # Only one of two face centroids becomes hidden. A 50% quota still passes.
        cover=tr.creation.box([.1,.1,.1]).apply_translation(src.triangles_center[4])
        m=dict(group=np.zeros(12),piece=np.zeros(12,dtype=int))
        item=dict(name='trim',select={'piece':[0]},nodes=['panel'],tolerance=.001,
                  eyes=[[0,0,1],[.01,0,1]],min_fraction=.5)
        out=check(src,dict(panel=src,cover=cover),m,dict(detail_checks=[item]),'r',dict(panel=src))
        self.assertEqual(out['issues'],['detail regression:trim:0'])
        views=out['regions']['trim']['pieces'][0]['views']
        self.assertTrue(any(v['lost'] and v['loss_example']['face']==4 for v in views))

    def test_cover_and_evidence(self):
        src=tr.creation.box([1,1,1])
        inner=src.copy().apply_scale(.998)
        source=tr.util.concatenate([inner,src])
        cfg=dict(workflow=6,regions=[dict(name='trim',primary=True),dict(name='other',primary=True)],
                 detail_checks=[dict(name='small',nodes=['light'],select={'piece':[0]},
                                     tolerance=.008,eyes=[[0,0,1],[.2,0,1]])],
                 detail_notes=[dict(name='case',reason='shell',select={'piece':[1]})])
        m=dict(piece=np.repeat([0,1],12),group=np.zeros(24))
        self.assertIn('unseen:small:0',check(source,dict(light=inner),m,cfg,'k')['issues'])
        cfg['detail_checks'][0]['source_cover']=.002
        self.assertFalse(check(source,dict(light=inner),m,cfg,'k')['issues'])
        self.assertIn('no local evidence:other',coverage(cfg,dict(light=dict(region='trim'))))

    def test_interior_holes(self):
        full=tr.creation.box([1,1,1])
        cut=full.submesh([np.flatnonzero(full.face_normals[:,0]<.9)],append=True)
        plans=[dict(name='rail',nodes=['outer'],path=[[0,0,-.3],[0,0,.3]],rays=500)]
        def test(a,b):
            return shell_checks(a,dict(outer=b,hidden=full),plans,'r')['rail']
        self.assertFalse(test(cut,cut)['failed'])
        self.assertGreater(test(full,cut)['samples']['new_hole'],0)
        self.assertGreater(test(cut,full)['samples']['sealed_opening'],0)
        self.assertEqual(test(full,cut),test(full,cut))

    def test_isolated_reference(self):
        full=tr.creation.box([1,1,1])
        cut=full.submesh([np.flatnonzero(full.face_normals[:,0]<.9)],append=True)
        src=tr.util.concatenate([cut,full])
        (self.p/'input').mkdir()
        np.savez(self.p/'input/mesh.npz',v=src.vertices,f=src.faces,offsets=[0,len(cut.faces),len(src.faces)])
        row=dict(name='shell',nodes=['shell'],groups=[0],path=[[0,0,-.2],[0,0,.2]],rays=500)
        def inspect():
            return shell_checks(src,dict(shell=cut),[row],'r',self.p)['shell']
        self.assertFalse(inspect()['failed'])
        row['groups']=[1]
        self.assertTrue(inspect()['failed'])
        row['groups']=[2]
        with self.assertRaises(ValueError):
            inspect()

    def test_recompute_decline_in_holdout(self):
        from shape_advice import review
        def report(seed,plan,hit):
            v=dict(before=dict(hit=99,union=100),after=dict(hit=hit,union=100),eye=[0,1,0])
            return dict(workflow=6,comparison='revision',additional_hashes=['x','y','z'],
                        status='checked',input_hashes=['a','b','c',plan,plan],limits={},source='src',
                        geometry_hash='hash',count=1,seed=seed,pixels=200,flags=[],
                        regions={'all':dict(iou=hit/100,mean=0,views=[v])})
        reports=[report('a',1,100),report('a',2,100),report('b',1,98)]
        self.assertEqual(review(reports)['status'],'reject')
        reports[-1]=report('b',1,99)
        self.assertEqual(review(reports)['status'],'checked')
        reports[-1]['additional_hashes'][1]='another'
        with self.assertRaises(ValueError):
            review(reports)

    def test_shared_camera_regression(self):
        src=tr.creation.box([1,1,1])
        smaller=src.copy().apply_scale(.95)
        bad=visible(src,smaller,'r',100,2,src)
        self.assertTrue(any(v['change']<0 for v in bad['views']))
        same=visible(src,src,'r',100,2,src)
        self.assertTrue(all(v['change']==0 for v in same['views']))

    def test_guid_and_scale(self):
        folder=self.p/'draft'
        def block(x):
            return prism([[x,0,0],[x+1,0,0],[x+1,1,0],[x,1,0]],[0,0,1],2.5),'prism4'
        emit(folder,dict(a=block(0),b=block(2)))
        data=load(folder/'skins.json')
        b=ET.parse(folder/'skins.blocks.xml').getroot()
        b[:]=list(reversed(list(b)))
        machine=ET.Element('Machine')
        machine.append(b)
        path=self.p/'test.bsg'
        def read():
            ET.ElementTree(machine).write(path)
            return read_save(folder,data,path,{})[2]
        self.assertFalse(read()['issues'])
        pos=b[0].find('Transform/Scale')
        pos.set('z',str(float(pos.get('z'))*1.8))
        self.assertIn('preview drift:b',read()['issues'])
        b[0].set('guid',b[1].get('guid'))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            read()

    def test_four_belts_and_ambiguous_wheel(self):
        (self.p/'input').mkdir()
        boxes=[]
        for x in [-3,-1,1,3]:
            boxes.append(tr.creation.box([1,1.4,5]).apply_translation([x,.7,0]))
            for z in [-1.8,-.6,.6,1.8]:
                boxes.append(tr.creation.box([.8,1,1]).apply_translation([x,.55,z]))
        m=tr.util.concatenate(boxes)
        np.savez(self.p/'input/mesh.npz',v=m.vertices,f=m.faces,offsets=np.arange(21)*12)
        gr=dict(track=list(range(0,20,5)),wheel=[i for i in range(20) if i%5])
        units=wheels(self.p,gr,2.5)
        self.assertEqual(sum(k.startswith('track_') for k in units),16)
        self.assertEqual(sum(k.startswith('wheel_') for k in units),16)
        gr['track'].append(0)
        with self.assertRaises(ValueError):
            wheels(self.p,gr,2.5)

    def test_surface_interfaces(self):
        a=tr.creation.box([1,1,1])
        row=dict(name='joint',nodes=['a'],path=[[0,0,-.2],[0,0,.2]],
                 eye=[0,1,0],across=[1,0,0],half=.2,max_jump=.01)
        state=local_checks(self.p,a,dict(a=a),dict(continuous_strips=[row]))
        self.assertFalse(state['issues'])
        row['half']=.7
        self.assertIn('strip:joint',local_checks(self.p,a,dict(a=a),dict(continuous_strips=[row]))['issues'])
