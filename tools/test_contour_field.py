# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest
import numpy as np
import trimesh as tr
from contour_field import observe, solve, move, stencil, edges
from rim_continuity import propose
from hybridfit.codec import sample,Spec


def sheet(x,z=0):
    pts=np.array([[x,0,z],[x+1,0,z],[x+1,1,z],[x,1,z]],float)
    return Spec(pts,(pts+np.roll(pts,-1,0))*.5,scale=[.001]*3,thickness=10)


class Contour(unittest.TestCase):
    def test_stencil(self):
        pts=np.array([[-.123,.7,1.85],[0,0,0],[.16,.27,.9999]])
        coords,w=stencil(pts,0,.05)
        self.assertTrue(np.allclose((coords*w[...,None]).sum(1)*.05,pts))

    def test_rim_observations(self):
        m=np.zeros((24,45),bool);m[3:21,11:30]=1
        p,ids,n=edges(m)
        self.assertEqual(len(p),2*(18+19))
        self.assertTrue(np.all(m.ravel()[ids]))
        self.assertTrue(((p-[11.5,20])*n).sum(1).min()>0)

    def test_displaced_ellipsoid(self):
        ref=tr.creation.icosphere(subdivisions=2).apply_scale([1.7,.91,.71])
        diff=np.array([.037,.012,-.028])
        target=ref.copy().apply_translation(-diff)
        a=observe(ref,{'a':target},['a'],'new',pixels=156,views=8,reach=.035)
        field=solve(a,ref.bounds[0],ref.scale*.1)
        pred=field(a[:,:3])
        self.assertGreater(np.mean(pred@diff),0)
        self.assertLess(np.mean(abs((pred*a[:,3:6]).sum(1)-a[:,6])),np.mean(abs(a[:,6])))
        with self.assertRaises(ValueError):
            observe(ref,{'other':target},['a'],'new')

    def test_rigid_and_lock(self):
        a=dict(s=sheet(0),t=sheet(1))
        b=move(a,{'s':'rigid'},lambda p:p+.5,1,.02)
        self.assertIs(a['t'],b['t'])
        delta=b['s'].nodes-a['s'].nodes
        self.assertTrue(np.allclose(delta,delta[0]))
        self.assertLessEqual(np.linalg.norm(delta[0]),.020001)

    def test_smooth_seat_and_independent_joint(self):
        src=tr.creation.box([2,1,.01]).apply_translation([1,.5,0])
        parts=dict(a=sheet(0),b=sheet(1.002,.004))
        geo=tr.util.concatenate([sample(a)for a in parts.values()])
        def run(island):
            return propose(src,geo,parts,1,dict(a=1,b=island),[('a','b')],{'a'})
        self.assertFalse(run(2)[1])
        new,log=run(1)
        self.assertTrue(log)
        self.assertIs(new['a'],parts['a'])
        self.assertLess(abs(new['b'].mids[3,2]),.004)

    def test_hard_fold_not_flattened(self):
        parts=dict(a=sheet(0),b=sheet(1))
        xyz=np.array([[1,0,0],[2,0,.8],[2,1,.8],[1,1,0]])
        parts['b']=Spec(xyz,(xyz+np.roll(xyz,-1,0))*.5,scale=[.001]*3,thickness=10)
        geo=tr.util.concatenate([sample(a)for a in parts.values()])
        trial,log=propose(geo,geo,parts,1,dict(a=1,b=1),[('a','b')])
        self.assertEqual(log,[])
        self.assertIs(trial['b'],parts['b'])

    def test_section_events(self):
        from section_events import drops
        parts=[tr.creation.box([1.,2.,h]).apply_translation([i+.5,0,h/2]) for i,h in enumerate([1.,.87,.73])]
        s=np.zeros((7,3));s[:,1]=np.linspace(-.7,.7,len(s))
        result=drops(tr.util.concatenate(parts),s,[1,0,0],[0,0,1],3,.5,.08,.005)
        self.assertTrue(np.allclose([r['distance'] for r in result],[1,2],atol=.01))
        self.assertFalse(drops(parts[0],s,[1,0,0],[0,0,1],3,.5,.08,.005))

    def test_partial_join(self):
        from rim_continuity import follow_segment
        a=sheet(0);b=sheet(1.005)
        b.nodes[:,1]*=.5;b.mids[:,1]*=.5
        trial=follow_segment(a,1,b,3,[.5,0],[0,0,1],.01)
        self.assertLess(trial.mids[3,0],1)
        with self.assertRaises(ValueError):
            follow_segment(a,1,b,3,[1,.5],[0,0,1],.01)

    def test_single_regression_is_not_averaged(self):
        from contour_field import per_view
        a=dict(cameras='x',views=[[.8],[.91]])
        b=dict(cameras='x',views=[[.7],[.92]])
        trial=dict(cameras='x',views=[[.94],[.919]])
        self.assertEqual(per_view(trial,[a,b])['regressed'],[1])
        with self.assertRaises(ValueError):
            per_view(trial,[dict(a,cameras='y')])

    def test_backtrack_incident_group(self):
        from rim_continuity import backtrack_group
        from dataclasses import replace
        a=sheet(0); b=sheet(1)
        nodes=a.nodes.copy();nodes[2]=nodes[1]
        fail=replace(a,nodes=nodes)
        valid=replace(b,nodes=b.nodes+.01,mids=b.mids+.01)
        result,step=backtrack_group(dict(a=a,b=b),dict(a=fail,b=valid),['a','b'],1.)
        self.assertLess(step,1.)
        self.assertTrue(np.allclose(result['b'].nodes,b.nodes+step*.01))

if __name__=='__main__':unittest.main()
