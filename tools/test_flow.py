import unittest
import numpy as np,trimesh as tr
from hybridfit.codec import Spec,entry
from arcfit import discover,patch,cp,spin
from flow import component_graph
from assembly_rays import probes
from optics import assess
class FreshModel(unittest.TestCase):
    def test_geometry_changes(self):
        for num,offset,scale in [(2,1.1,.8),(3,-2,1.1),(5,.002,1.35)]:
            data={'records':{},'game_units_per_source':1.8};labels={}
            for i in range(num):
                a,b=np.linspace(0,2.55,num+1)[i:i+2]
                def pos(t,r,y):return np.array([np.sin(t)*r,y,-np.cos(t)*r])
                q=[pos(a,1,0),pos(b,1,0),pos(b,.65,.63),pos(a,.65,.63)]
                m=[pos((a+b)/2,1,0),pos(b,.91,.32),pos((a+b)/2,.65,.63),pos(a,.91,.32)]
                for side in [1,-1]:
                    key=str((side,i))
                    v,w=[(np.roll(c,i,axis=0)*[side,1,1]*scale+[offset,.2,-.7])*1.8 for c in (q,m)]
                    sp=Spec(v,w,pos=v[0],scale=[.003]*3,thickness=10.)
                    data['records'][key]=entry(sp,'coons',[key])
                    labels[key]={'layer':'A'}
            x,=discover(data,labels)
            self.assertEqual(num,len(x.pos))
            p=spin(patch(cp(x.q[None],x.order),x.t[None],x.N),-x.order)
            np.testing.assert_allclose(p,x.actual(),atol=4e-6)
            for k in x.pos:labels[k]['layer']='B'
            self.assertFalse(list(discover(data,labels)))
    def test_behind_opening(self):
        a=tr.creation.box([1,1,.03]);b=a.copy().apply_translation([0,0,.2])
        plan=[{'name':'cut','from':[0,0,1.],'to':[0,0,-1.],'radius':.1,'tolerance':.03}]
        self.assertFalse(probes(a,a,plan)[0]['failed'])
        self.assertTrue(probes(a,tr.util.concatenate([a,b]),plan)[0]['failed'])
    def test_contacts(self):
        x=tr.creation.box()
        self.assertEqual(len(component_graph({'a':x,'b':x.copy().apply_translation([1,0,0])})['components']),2)
        self.assertEqual(len(component_graph({'a':x,'b':x.copy().apply_translation([.999,0,0])})['components']),1)
    def test_reject_loss(self):
        a={'mean':.01,'p95':.03,'iou':.96}
        self.assertEqual(assess(a,dict(a,iou=.945),1)['failed'],['iou'])
        self.assertEqual(assess(a,dict(a,p95=.041),1)['failed'],['p95'])
if __name__=='__main__':unittest.main()
