# Besiege LowPoly | Copyright (c) 2026 xsd
"""Analytic wheeled fixture, independent source triangles, negative controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import trimesh as tr
from parts import scan
from hybridfit.codec import controls, prism, dump, entry
from hybridfit.primitive import cylinder
from visual import audit, emit, inventory, layers_for, seam


def box(lo, hi):
    x,y,z=lo
    X,Y,Z=hi
    return prism([[x,y,z],[X,y,z],[X,Y,z],[x,Y,z]], [0,0,Z-z], 2.5), 'prism4'


class RoadFixture(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=p=Path(tmp.name)
        (p/'input').mkdir()
        meshes=[]
        self.units={}
        def part(name,a,b):
            a,b=map(np.asarray,(a,b))
            meshes.append(tr.creation.box(extents=b-a).apply_translation((a+b)/2))
            self.units[name]=box(a,b)
        part('frame_deck',[-1,.82,-2.2],[1,1.1,2.2])
        part('frame_sill',[-1,.36,-.64],[1,.85,.64])
        part('cabin_roof',[-.88,1.75,-1.1],[.88,1.86,1.1])
        for i,z in enumerate([-1,.85]):
            part('cabin_post'+str(i),[-.8,1.05,z],[.8,1.8,z+.14])
        for i,z in enumerate([1.25,-1.25]):
            part('frame_axle'+str(i),[-.89,.32,z-.08],[.89,.48,z+.08])
            part('frame_mount'+str(i),[-.32,.4,z-.075],[.32,.95,z+.075])
        for i in range(4):
            s=(-1)**i
            a=np.array([.76*s,.4,1.25*(-1)**(i//2)])
            b=a+[.31*s,0,0]
            meshes.append(tr.creation.cylinder(radius=.4,segment=[a,b],sections=96))
            self.units['wheel'+str(i)+'_disc']=(controls(*cylinder(a*2.5,b*2.5,1.)),'circle')
        obj=tr.util.concatenate(meshes)
        src=p/'input/mesh.npz'
        np.savez(src,v=obj.vertices,f=obj.faces,offsets=np.cumsum([0]+[len(m.faces) for m in meshes]))
        scan(SimpleNamespace(src=src,out=p/'inventory',blind=False,angle=12))
        dump(p/'input/input.json',{'hash':'analytic'})
        pref=[k.split('_')[0] for k in self.units]
        rows=[dict(name=k,status='kept',note='analytic geometry',
                   select=dict(group=[i for i,v in enumerate(pref) if v==k])) for k in sorted(set(pref))]
        dump(p/'plan.json',rows)
        self.cfg=dict(obj_hash='analytic',regions=[
            dict(name=r['name'],sources=[r['name']],prefixes=[r['name']],primary=True) for r in rows],
            layers={k:k for k in pref},join=[['frame_axle0','wheel0_disc']],
            clear=[['frame_deck','wheel0_disc']],
            probes=[dict(name='window',**{'from':[-2,1.43,0]},to=[2,1.43,0],radius=.16,tolerance=.03),
                    dict(name='arch',**{'from':[1.3,.77,1.5]},to=[.65,.77,1.5],radius=.025,tolerance=.01)])
        self.protocol=p/'protocol.json'
        dump(self.protocol,self.cfg)

    def check(self):
        emit(self.p/'draft',self.units,layers=layers_for(self.units,self.cfg))
        return audit(self.p,self.p/'draft',self.protocol,self.p/'report',pixels=135)

    def test_wheels(self):
        report=self.check()
        self.assertEqual(report['flags'],[])
        self.assertEqual(report['coverage']['groups'],13)
        self.assertEqual(len(report['regions']['all']['views']),12)
        self.assertEqual(len(set(v['layer'] for v in report['ownership'].values())),6)
        with self.assertRaisesRegex(ValueError,'Stale preview'):
            (self.p/'draft/all.glb').write_bytes(b'bad')
            audit(self.p,self.p/'draft',self.protocol,self.p/'bad')

    def test_obstruction_and_detachment(self):
        self.units['cabin_block']=box([-.8,1.,-.3],[.8,1.79,.35])
        self.units['frame_deck']=box([-1,.68,-2.2],[1,1.1,2.2])
        self.units['wheel2_disc']=box([2,0,0],[2.1,.8,.8])
        report=self.check()
        for key in ('probes 0','probes 1','clear frame_deck wheel0_disc',
                    'unregistered component or missing separation','wheel2 silhouette'):
            self.assertIn(key,report['flags'])

    def test_assignment(self):
        self.cfg['regions'].pop()
        dump(self.protocol,self.cfg)
        with self.assertRaisesRegex(ValueError,'Unmeasured'):
            inventory(self.p,self.protocol)
        with self.assertRaisesRegex(ValueError,'Inventory'):
            (self.p/'inventory/faces.npz').write_bytes(b'bad')
            inventory(self.p,self.protocol)

    def test_advice(self):
        from shape_advice import local, advise
        x,y=np.meshgrid(np.linspace(-1,1,9),np.linspace(-1,1,9))
        for name,z in [('plane',x*0),('dome',x*x+y*y),('strip',x*x),('saddle',x*x-y*y)]:
            p=np.stack([x,y,.16*z],-1).reshape(-1,3)
            for scale in (1.e-4,100):
                self.assertEqual(local(np.roll(p,1,axis=1)*scale)['kind'],name)
        self.assertEqual(local(p[:5])['kind'],'uncertain')
        advise(self.p,self.p/'hints',32)
        with np.load(self.p/'hints/boundaries.npz') as e:
            self.assertGreater(len(e['protected']),0)

    def test_trade(self):
        from shape_advice import trade
        from copy import deepcopy
        a=self.check()
        b=deepcopy(a)
        b['regions']['all']['skins'].append('trial')
        b['regions']['all']['iou']-=.1
        self.assertAlmostEqual(trade(a,b)['rows'][0]['iou_per_added'],-.1)
        b['seed']='different'
        with self.assertRaisesRegex(ValueError,'settings'):
            trade(a,b)

    def test_rim_and_reversal(self):
        from paired_views import crossings, rim_edges
        stripe=np.array([[3,3,1,1,3,3]])
        for sample in (stripe,stripe.T):
            self.assertEqual(crossings(sample),1)
            self.assertEqual(crossings(np.where(sample==1,-1,sample)),0)
        hull=tr.convex.convex_hull(
            [[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]])
        edges, mapped=rim_edges(hull,dict(kind='prism3',grid=[1,1]))
        self.assertFalse(mapped)
        self.assertTrue((edges==-1).all())

    def test_pair_replay(self):
        from paired_views import run
        from shape_advice import trade
        from copy import deepcopy
        baseline=self.check()
        trial=deepcopy(baseline)
        region=trial['regions']['cabin']
        region['views'][0]['iou']-=.03
        # Even a constant summary can hide a lost view.
        self.assertIn('cabin',trade(baseline,trial)['recheck'])
        args=(self.p,self.protocol,self.p/'draft')
        same=run(*args,self.p/'draft',['cabin'],132,'shared')
        a=same['regions']['cabin']
        self.assertEqual(len(a['views']),14)
        self.assertFalse(a['review'])
        self.assertEqual(a['edge_hits']['before'],a['edge_hits']['after'])
        self.assertTrue(a['edge_hits']['before'])
        self.assertAlmostEqual(a['worst_change'],0)
        self.units['cabin_roof']=box([-.35,1.75,-1.1],[.35,1.86,1.1])
        emit(self.p/'smaller',self.units,layers=layers_for(self.units,self.cfg))
        b=run(*args,self.p/'smaller',['cabin'],132,'shared')['regions']['cabin']
        self.assertTrue(b['review'])
        self.assertLess(b['after']['mean'],b['before']['mean'])
        self.assertLess(b['worst_change'],-.05)
        (self.p/'smaller'/'all.glb').write_bytes(b'stale')
        with self.assertRaisesRegex(ValueError,'Stale preview'):
            run(*args,self.p/'smaller',['cabin'],132,'shared')

    def test_mirror_and_common_projection(self):
        from mirror_contact import suggest
        from contour_guard import joint_masks
        from hybridfit.ray import engine
        from hybridfit.codec import Spec
        from copy import deepcopy
        # Extruded arch rotated around the scene. The tool receives the plane.
        nodes=np.array([[0,0,0],[1,-.4,0],[1,-.4,2],[0,0,2.]])
        mids=(nodes+np.roll(nodes,-1,0))/2
        mids[3,1]+=.11
        mids[1,1]+=.11
        for turn in range(3):
            rot=lambda a:np.roll(a,turn,axis=-1)
            sp=Spec(rot(nodes),rot(mids),scale=[.002]*3,thickness=10)
            rec=dict(spec=vars(sp))
            old=deepcopy(nodes)
            row=suggest(rec,3,1,[*rot([1,0,0]),0])
            self.assertLess(np.max(abs(row['after'])),.1*np.max(abs(row['before'])))
            self.assertTrue(np.array_equal(nodes,old))
            with self.assertRaisesRegex(ValueError,'Plane normal'):
                suggest(rec,3,1,[*rot([-1,0,0]),0])
        cube=tr.creation.box()
        moved=cube.copy().apply_translation([2,0,0])
        origins=np.array([[0.,0,4],[2,0,4],[3,0,4]])
        rays=np.tile([0.,0,-1],(3,1))
        a,b=joint_masks(engine(cube),[engine(moved),engine(cube)],origins,rays)
        self.assertEqual(a.tolist(),[True,True,False])
        self.assertEqual(b.tolist(),[True,False,False])

    def test_contour_panel_attribution(self):
        from contour_guard import attribution
        # Different face counts and order in the two drafts. The first ray
        # hits static geometry, so the changed panels can never own it.
        ref=np.array([True,True,False,False,True,False])
        trace=[np.array([0,2,-1,-1,-1]),np.array([-1,-1,1,0,-1]),np.arange(6)>0]
        panels=attribution(ref,trace,[np.array(['left','left','cap']),np.array(['cap','right'])])
        self.assertEqual(panels,dict(new_missing={'left':1},fixed_extra={'cap':1},
                                     new_extra={'right':1},fixed_missing={'cap':1}))

    def test_missing_depths_follow_occluded_reference(self):
        from contour_guard import missing_depths
        surface=tr.Trimesh([[-1,-1,0],[1,-1,0],[0,1,0]],[[0,1,2]],process=False)
        ref=surface.copy().apply_translation([0,0,-5])
        o=np.array([[0.,0.,1.],[0.,0.,2.]])
        d=np.tile([0.,0.,-1.],(2,1))
        trace=[np.array([0]),np.array([-1]),np.array([False,True])]
        r=missing_depths(ref,surface,np.array([-1,0]),trace,o,d,[np.array(['shell'])])
        self.assertEqual(r[0]['offset'],5.)
        np.testing.assert_allclose(r[0]['reference'],[0.,0.,-5.])
        self.assertEqual(r[0]['panel'],'shell')

    def test_support_separates_accessory_and_rotates(self):
        from section_support import directions, support, compare
        shell=tr.creation.box(extents=[2.,1.,3.])
        extra=tr.creation.box(extents=[.4,.2,1.]).apply_translation([1.1,0.,0.])
        assembly=tr.util.concatenate([shell,extra])
        n,dirs=directions([0,0,1],[1,0,0],16)
        z=[-.8,0.,.8]
        a,b=[support(m,n,dirs,z) for m in [shell,assembly]]
        np.testing.assert_allclose(b[:,0]-a[:,0],[0.,.3,0.])
        transform=tr.transformations.rotation_matrix(.8,[1.,4.,2.])
        axes=transform[:3,:3].T
        c=support(assembly.apply_transform(transform),*directions(axes[2],axes[0],16),z)
        np.testing.assert_allclose(c,b)
        self.assertEqual(compare(a,b,a)['worse'],0)
        self.assertGreater(compare(a,a,b)['worse'],0)
        with self.assertRaisesRegex(ValueError,'No section'):
            support(shell,n,dirs,[0.,3.])

    def test_support_plan_locks_source_and_measures_all(self):
        from section_support import run
        from parts import digest
        a=self.p/'draft'
        emit(a,self.units,layers=layers_for(self.units,self.cfg))
        plan=dict(axis=[0,0,1],across=[1,0,0],stations=[-.4,.4],bearings=16,
                  source=digest(self.p/'input/mesh.npz'),panels=['frame_deck'])
        with np.load(self.p/'inventory/faces.npz') as ids:
            plan['islands']=[int(ids['island'][0])]
        report=run(self.p,a,a,plan)
        self.assertEqual(report['shell']['worse'],0)
        self.assertGreater(report['attachment_extension'].max(),.5)
        plan['source']='changed'
        with self.assertRaisesRegex(ValueError,'Source'):
            run(self.p,a,a,plan)

    def test_fan_follows_intrinsic_axis_rotation(self):
        from contour_guard import axis_fan
        rot=tr.transformations.rotation_matrix(.71,[2.,3.,4.])[:3,:3]
        a=axis_fan(np.eye(3),'test',5)
        b=axis_fan(rot,'test',5)
        self.assertEqual(a.shape,(15,3))
        self.assertTrue(np.allclose(a@rot,b))
        self.assertTrue(np.allclose(np.linalg.norm(a,axis=1),1))
        self.assertFalse(np.allclose(a,axis_fan(np.eye(3),'fresh',5)))
        self.assertEqual(axis_fan(rot,'test',0).shape,(0,3))

    def test_phase_diagnostics_do_not_hide_one_lost_ray(self):
        from contour_guard import phase_check, measure
        class Plane:
            def __init__(self, edge):
                self.edge=edge
            def intersects_first(self, origins, rays):
                return np.where(origins[:,0] < self.edge, 0, -1)
        o=np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.],[1.,1.,1.]])
        d=np.tile([0.,0.,-1.],(4,1))
        ref=Plane(1.1)
        before=Plane(1.8)
        after=Plane(.99)
        mask=ref.intersects_first(o,d)>=0
        a,b=[measure(mask,t.intersects_first(o,d)>=0) for t in (before,after)]
        out=phase_check(ref,None,(before,after),o,d,(2,2),4,a,b)
        self.assertEqual(out['loss_count'],4)
        self.assertLess(out['samples'][0]['change'],0)
        self.assertGreater(out['pooled_change'],0)

    def test_frozen_contours(self):
        from contour_guard import run, losses, difference
        from rim_visibility import run as rims, joins
        from copy import deepcopy
        from shape_advice import review
        a=self.check()
        self.units['cabin_roof']=box([-.35,1.75,-1.1],[.35,1.86,1.1])
        emit(self.p/'smaller',self.units,layers=layers_for(self.units,self.cfg))
        args=(self.p,self.protocol,self.p/'draft',self.p/'smaller')
        report=run(*args,132,2,'road',phases=2,fan=1)
        for loss in report['losses']:
            view=report['regions'][loss['region']]['views'][loss['index']]
            self.assertEqual(view['diagnostic']['samples'][0]['change'],loss['change'])
            self.assertEqual(len(view['diagnostic']['samples']),4)
        self.assertEqual(report['status'],'reject')
        self.assertEqual(report['changed'],['cabin_roof'])
        self.assertTrue(report['regions']['frame']['identical'])
        self.assertEqual(len(report['regions']['cabin']['views']),24)
        for v in report['regions']['cabin']['views']:
            counts=v.get('panels',{})
            self.assertEqual(sum(sum(a.values()) for a in counts.values()),v['differing'])
            self.assertTrue(all(set(a)<={'cabin_roof'} for a in counts.values()))
        self.assertLess(difference(dict(hit=99999,union=100000),dict(hit=99998,union=100000)),0)
        # Recompute on merge, even when someone edits the summary.
        report['losses']=[]
        report['status']='no_sampled_loss'
        self.assertTrue(losses(report))
        a['input_hashes'][:3]=report['after']
        b,c=deepcopy(a),deepcopy(a)
        b['input_hashes'][4]='second'
        c['seed']='heldout'
        with self.assertRaisesRegex(ValueError,'Missing contour'):
            review([a,b,c],[report])
        other=deepcopy(report)
        other['protocol'][1]='second'
        self.assertEqual(review([a,b,c],[report,other])['status'],'reject')
        replay=[report,other]
        extra=deepcopy(replay)
        for row in extra:
            row['seed']='unused'
        with self.assertRaisesRegex(ValueError,'Missing independent contour'):
            review([a,b,c],replay,replay)
        with self.assertRaisesRegex(ValueError,'Missing prior directions'):
            review([a,b,c],extra,replay)
        result=review([a,b,c],replay+extra,replay)
        self.assertEqual(result['replay'],dict(replayed=2,added=2))
        altered=deepcopy(replay+extra)
        altered[0]['regions']['all']['views'][0:2]=altered[0]['regions']['all']['views'][2:4]
        with self.assertRaisesRegex(ValueError,'directions changed'):
            review([a,b,c],altered,replay)
        walls=rims(*args[2:],8)
        changed=next(r for r in walls['changes'] if abs(r['growth'])>0)
        walls['joins']=joins(walls, {'fixture':[changed['edge']]})
        walls['joins']['fixture']['after']=9999
        with self.assertRaisesRegex(ValueError,'A repair requires'):
            review([a,b,c],replay+extra,replay,repair=True)
        result=review([a,b,c],replay+extra,replay,walls,repair=True)
        self.assertEqual(result['joins']['fixture']['after'],changed['after'])
        walls['hashes'][0]='unrelated'
        with self.assertRaisesRegex(ValueError,'Wall evidence'):
            review([a,b,c],replay+extra,replay,walls)
        other['after'][0]='unrelated'
        with self.assertRaisesRegex(ValueError,'another revision'):
            review([a,b,c],[report,other])
        report['regions']['all']['views'].pop()
        with self.assertRaisesRegex(ValueError,'Incomplete camera'):
            losses(report)
        walls=rims(*args[2:],8)
        changed=next(r for r in walls['changes'] if abs(r['growth'])>0)
        check=joins(walls, {'fixture':[changed['edge']]})
        self.assertEqual(check['fixture']['increased'], changed['growth']>0)
        with self.assertRaisesRegex(ValueError,'Unknown'):
            joins(walls, {'fixture':['missing/0']})
        self.assertTrue(all(0<=v['hits']<=v['sampled'] for v in walls['after']['edges'].values()))

    def test_combined_review(self):
        from shape_advice import review
        from copy import deepcopy
        a=self.check()
        b,c=deepcopy(a),deepcopy(a)
        with self.assertRaisesRegex(ValueError,'partition'):
            review([a,b,c])
        b['input_hashes'][4]='second'
        with self.assertRaisesRegex(ValueError,'seed'):
            review([a,b,c])
        c['seed']='heldout'
        self.assertEqual(review([a,b,c])['status'],'checked')
        b['flags'].append('bad aperture')
        self.assertEqual(review([a,b,c])['status'],'review')
        c['input_hashes'][2]='other model'
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            review([a,b,c])

    def test_joint_interior(self):
        from junctions import sweeps
        # Same exterior envelope, shared support and ends. A buried notch is
        # only visible in the middle. Compare through the entire assembly.
        panel=tr.creation.box(extents=[3,1,1])
        support=tr.creation.box(extents=[3,.8,1]).apply_translation([0,-.1,0])
        sections=[tr.creation.box(extents=[1,1,1]).apply_translation([i,0,0]) for i in (-1,1)]
        notch=tr.util.concatenate([support]+sections)
        row=dict(name='join',origin=[-1.4,2,-.45],along=[2.8,0,0],across=[0,0,.9],
                 ray=[0,-3,0],samples=[57,19],limit=.25,step=.03)
        self.assertFalse(sweeps(panel,panel,[row])[0]['failed'])
        self.assertFalse(sweeps(notch,notch,[row])[0]['failed'])
        check=sweeps(panel,notch,[row])[0]
        self.assertTrue(check['failed'])
        self.assertAlmostEqual(check['along']['value'],.2,places=5)
        self.assertAlmostEqual(check['across']['value'],0,places=5)
        gap=tr.util.concatenate(sections)
        self.assertGreater(sweeps(panel,gap,[row])[0]['missed'],0)
        with self.assertRaisesRegex(ValueError,'opening'):
            sweeps(gap,panel,[row])
        with self.assertRaisesRegex(ValueError,'orthogonal'):
            sweeps(panel,panel,[dict(row,ray=[0,1,1])])

    def test_closed_crease(self):
        from junctions import sweeps
        # Ridge has no hole, and small increases in depth at every step.
        panel=tr.creation.box(extents=[3,1,1])
        ridge=panel.copy()
        ridge.vertices[:,1]-=.12*np.abs(ridge.vertices[:,0])
        ridge=tr.util.concatenate([ridge,tr.creation.box(extents=[.01,1,1])]).convex_hull
        row=dict(name='ridge',origin=[-1.4,2,-.45],along=[2.8,0,0],across=[0,0,.9],
                 ray=[0,-3,0],samples=[57,19],limit=.25,step=.03,span=3,bend_deg=8)
        self.assertFalse(sweeps(ridge,ridge,[row])[0]['failed'])
        result=sweeps(panel,ridge,[row])[0]
        self.assertLess(result['along']['value'],.03)
        self.assertTrue(result['failed'])
        self.assertGreater(result['bend_along']['value'],12)
        self.assertAlmostEqual(result['bend_along']['point'][0],0,places=4)
        with self.assertRaisesRegex(ValueError,'span'):
            sweeps(panel,ridge,[dict(row,span=10)])

    def test_seam(self):
        a=entry(*box([0,0,0],[1,1,.1]),[])
        b=entry(*box([1,0,0],[2,1,.1]),[])
        c=dict(a=['a',1,1],b=['b',3,1],tolerance=.001)
        self.assertFalse(seam(dict(a=a,b=b),2.5,c)['failed'])
        self.assertTrue(seam(dict(a=a,b=a),2.5,c)['failed'])
        c['b'][-1]=-1
        self.assertTrue(seam(dict(a=a,b=b),2.5,c)['failed'])


if __name__=='__main__':
    unittest.main()
