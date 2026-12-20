# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from fixed_light import compare,frame,scan,scene,review


class FixedLight(unittest.TestCase):
    def setUp(self):
        self.flat=np.zeros((13,47,5))
        self.flat[:,:,2]=1
        self.pitch=(.02,.004)

    def test_wall_and_reverse(self):
        ridge=self.flat.copy()
        ridge[:,12:16,:3]=[.8,0,.6]
        ridge[:,12:16,4]=1
        v=compare(self.flat,ridge,self.pitch)
        self.assertEqual(v['jumps'],26)
        self.assertEqual(v['wall_jumps'],26)
        self.assertEqual(v['axes'][0]['jumps'],0)
        w=compare(ridge,self.flat,self.pitch)
        self.assertEqual(w['weak_creases'],26)
        self.assertEqual(w['jumps'],0)
        self.assertEqual(compare(ridge,ridge,self.pitch)['jumps'],0)

    def test_shift_mirror_both_axes(self):
        for axis in [0,1]:
            a=np.swapaxes(self.flat,0,axis).copy()
            b=a.copy()
            a[2:5,:,:3]=[1,0,0]
            b[4:7,:,:3]=[1,0,0]
            x=compare(a,b,self.pitch)
            self.assertGreater(x['weak_creases'],0)
            self.assertGreater(x['jumps'],0)
            y=compare(a[::-1],b[::-1],self.pitch)
            self.assertAlmostEqual(y.pop('normal_chord'),x.pop('normal_chord'))
            self.assertEqual(y,x)

    def test_misses_do_not_hide_defects(self):
        hole=self.flat.copy()
        hole[:,22]=np.nan
        x=compare(self.flat,hole,self.pitch)
        self.assertEqual(x['lost'],26+12)
        self.assertEqual(x['missing'],13)
        self.assertGreater(x['excess'],0)
        self.assertGreater(x['normal_chord'],0)
        self.assertEqual(compare(hole,self.flat,self.pitch)['filled'],13)

    def test_independent_models_and_sizes(self):
        for scale,angle in [(1,0),(.1,.49),(14,-.61)]:
            rot=tr.transformations.rotation_matrix(angle,[.4,.7,0])
            m=tr.creation.box(extents=np.array([1,.8,.26])*scale).apply_transform(rot)
            ref=tr.Trimesh(m.triangles.reshape(-1,3),np.arange(36).reshape(-1,3),process=False)
            ref.vertex_normals=np.repeat(m.face_normals,3,axis=0)
            w=dict(center=[0,0,0],width=.8*scale,height=.6*scale,columns=19,samples=61,
                   eye=rot[:3,2],scan=rot[:3,0])
            field=scan(scene(ref),frame(w))
            self.assertTrue(np.allclose(field[:,:,3],.13*scale))
            g={'piece':m};r={'piece':{'grid':[4,4]}}
            data,issues=review(ref,[(g,r),(g,r)],[dict(name='a',window=w)])
            self.assertFalse(issues)
            self.assertEqual(data['a']['results'][0]['jumps'],0)

    def test_invalid(self):
        with self.assertRaises(ValueError):compare(self.flat[:4],self.flat,self.pitch)
        with self.assertRaises(ValueError):compare(self.flat*np.nan,self.flat,self.pitch)
        with self.assertRaises(ValueError):frame(dict(center=[0,0,0],width=1,height=1,eye=[1,0,0],scan=[1,0,0]))


    def test_neighbours_from_source_with_occlusion(self):
        import tempfile
        from pathlib import Path
        from feature_neighbours import compare_parts
        for scale,theta in [(.31,.46),(6,1.27)]:
            front=tr.creation.box([.8,.4,.1]).apply_translation([0,0,.15])
            body=tr.creation.box([2.,1.8,.22])
            m=tr.util.concatenate([body,front])
            m.apply_scale(scale).apply_transform(tr.transformations.rotation_matrix(theta,[1,.25,.7]))
            ref=tr.Trimesh(m.triangles.reshape(-1,3),np.arange(72).reshape(-1,3),process=False)
            ref.vertex_normals=np.repeat(m.face_normals,3,axis=0)
            g={'m':m};r={'m':{'grid':[4,4]}}
            with tempfile.TemporaryDirectory() as d:
                root=Path(d)
                (root/'inventory').mkdir()
                np.savez(root/'inventory/faces.npz',group=np.repeat([0,1],12))
                cfg=[dict(name=k,select=dict(group=[i]))for i,k in enumerate(['base','feature'])]
                data,issues=compare_parts(root,ref,[(g,r),(g,r)],cfg)
                self.assertGreater(data['feature']['co_visible']['base'],0)
                self.assertNotIn('feature',issues)
                self.assertGreater(data['feature']['visible_samples'],0)

    def test_preflight_rejects_new_wall(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch as replace_func
        from test_skin_network import patch
        from hybridfit.codec import sample,checked
        from parts import digest
        from surface_search import propose
        from dataclasses import replace
        sp=patch(0)
        geo={'a':sample(sp)}
        x=geo['a']
        trial=replace(sp,nodes=sp.nodes+[.4,0,0],mids=sp.mids+[.4,0,0])
        rec={'a':dict(kind='curve',grid=[checked(sp).width,checked(sp).height])}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'input').mkdir()
            path=root/'input/corner_normals.npy'
            np.save(path,np.repeat(x.face_normals[:,None,:],3,axis=1))
            cfg=dict(repair_panels=['a'],corner_normals_sha256=digest(path),
                relief_windows=[dict(name='r',window=dict(center=[.5,.5,0],width=.8,height=.8,
                eye=[0,0,1],scan=[1,0,0],columns=13,samples=53))])
            with replace_func('optics.raw_mesh',return_value=x),replace_func('flowlines.screen',return_value={'cuts':{'runs':[]}}),replace_func('surface_search.variants',return_value=[(trial,dict(part='a'))]),replace_func('surface_search.select_trials',return_value=[0]):
                chosen,log=propose(root,{'a':sp},geo,rec,cfg,1,'test',views=[])
            self.assertIs(chosen['a'],sp)
            self.assertIn('regression missing',log['veto']['r'])
            self.assertEqual(log['selected'],[])


    def test_return_below_step_threshold_and_reversed_order(self):
        from feature_returns import survey
        x=np.linspace(0,1,121)
        wave=.04*np.cos(4*np.pi*x)
        for scale in [.01,2,7]:
            a=wave[None,:]*scale
            pitch=scale/120
            self.assertLess(np.abs(np.diff(a)).max(),pitch)
            self.assertEqual(survey(a,a,pitch)['source'],3)
            self.assertEqual(survey(a,a,pitch)['missing'],0)
            self.assertEqual(survey(a,-a,pitch)['missing'],3)
            self.assertEqual(survey(a,a*0,pitch)['missing'],3)
            self.assertEqual(survey(a*0,a,pitch)['extra'],3)

    def test_opening_is_not_a_depth_minimum(self):
        from feature_returns import turns
        x=np.r_[np.arange(22,0,-1),np.nan,np.arange(1,22)]
        self.assertEqual(turns(x,1),[])

    def test_second_batch_resolves_masks(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch as mock
        from test_skin_network import patch
        from hybridfit.codec import sample
        from surface_search import propose
        original=patch(0)
        cfg=dict(repair_panels=['panel'])
        pools=[(original,{'part':'panel'})]*2
        def select(data,pool,cuts,exclude):
            self.assertEqual(exclude,[] if not seen else [0])
            seen.append(1)
            return [len(seen)-1]
        seen=[]
        with tempfile.TemporaryDirectory() as d, mock('optics.raw_mesh',return_value=sample(original)),mock('flowlines.screen',return_value={'cuts':{'runs':[]}}),mock('surface_search.variants',return_value=pools),mock('surface_search.select_trials',side_effect=select),mock('surface_search.preflight',side_effect=[({},dict(veto={'frame':['regression jumps']})),({},dict(selected=[1]))]):
            _,log=propose(Path(d),{'panel':original},{'panel':sample(original)},
                          {'panel':{'kind':'curve'}},cfg,1,'retry',views=[])
            self.assertEqual(log['selected'],[1])
            self.assertEqual(len(log['attempts']),1)

    def test_short_peaks_cannot_buy_a_longer_line(self):
        from surface_search import line_load
        def score(values):
            r=dict(risks=[],folds=[],cuts=dict(runs=[]),shading=dict(interruptions=[],
                   jumps=[dict(span=d,mean_deg=angle) for d,angle in values]))
            return line_load(r)
        a=score([(.1,40),(.1,40)])
        b=score([(.5,20)])
        self.assertGreater(b['weighted_turn'],a['weighted_turn'])
        self.assertLess(b['jumps'],a['jumps'])
