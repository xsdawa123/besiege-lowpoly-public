"""Offline tests for post-export highlights and local refitting."""
import unittest
from types import SimpleNamespace
import numpy as np
from coach import Car, edge
from flow_review import scan, reversal, View, zones
from polish import normals, stencil, refine
from skin import Spec, Surface


class Highlights(unittest.TestCase):
    def sample(self, same=False, reference=False, separated=False, plain=False, walls=False):
        v=View([-1,.4,1.08],[0,0,0],96,96,72)
        y,x=np.indices((72,96))
        mask=x+y>=78
        n=np.zeros((72,96,3))
        n[:,:,2]=1
        m=n.copy()
        if not plain:
            m[mask]=[.5,0,np.sqrt(.75)]
        d=mask.astype(float)*(60 if separated else 0)
        j=mask.astype(int)*int(not same)
        a=(d,m if reference else n,np.zeros_like(j))
        b=(d,m,j)
        return scan(a,b,np.ones(1,bool),np.ones(2,bool),np.ones_like(mask),900,v,mask if walls else None)

    def test_rim_keeps_visible_evidence_and_real_joints(self):
        rows,marked,_=self.sample(same=True,walls=True)
        self.assertTrue(marked.any())
        self.assertEqual(rows[0]['kind'],'rim')
        self.assertEqual(self.sample(walls=True)[0][0]['kind'],'joint')

    def test_diagonal_seam(self):
        rows,mask,n=self.sample()
        self.assertEqual(n,96*72)
        self.assertTrue(mask.any())
        self.assertEqual(rows[0]['pair'],(0,1))
        self.assertAlmostEqual(rows[0]['bsg'],30)
        self.assertEqual(rows[0]['kind'],'joint')

    def test_buckle_inside_one_panel(self):
        rows,_,_=self.sample(same=True)
        self.assertEqual(rows[0]['kind'],'buckle')

    def test_exclude_real_crease_and_depth_step(self):
        for key in ['plain','reference','separated']:
            self.assertFalse(self.sample(**{key:True})[0])

    def test_reversal_with_smooth_neighbours(self):
        v=View([-1,.4,1.08],[0,0,0],160,160,120)
        y,x=np.indices((120,160))
        # A broad, symmetric ripple, with no anomalous single edge.
        phase=np.radians(11*np.cos(x*np.pi/40))
        n=np.zeros((120,160,3))
        n[:,:,2]=1
        m=n.copy()
        m[:,:,0]=np.sin(phase)
        m[:,:,2]=np.cos(phase)
        ids=x*0
        clean=(ids,n,ids)
        bent=(ids,m,ids)
        both=(np.ones(1,bool),np.ones(1,bool),x>=0,500,v)
        self.assertTrue(reversal(clean,bent,*both)[0])
        self.assertFalse(reversal(bent,bent,*both)[0])

    def test_no_invalid_region(self):
        for value in [[],[dict(name='x',box=[10,1,2,3,4,5])]]:
            with self.assertRaises(ValueError):
                list(zones(SimpleNamespace(cfg={'flow_zones':value})))

    def test_stencil_against_surface(self):
        for count in (3,4):
            p=np.array([[0.,0,0],[.28,0,0],[.25,.28,.03],[0,.25,.04]])[:count]
            c=(p+np.roll(p,-1,axis=0))*.5+[0,0,.012]
            s=Surface(Spec(p,c,pos=p[0],scale=(.1,)*3,thickness=.01))
            self.assertEqual((s.width,s.height),(5,5))
            n=normals(p,c,stencil(count==3))
            diff=(n*s.grid()[1]).sum(-1)
            np.testing.assert_allclose(abs(diff),1,atol=1.e-5)

    def test_untouched_curves_and_mirrors(self):
        c=Car(1.8)
        c.panel('a',[[40,0,0],[100,0,0],[100,0,200],[40,0,200]],pair=True)
        c.panel('b',[[100,0,0],[200,15,0],[200,15,200],[100,0,200]],pair=True)
        c.panel('x',[[300,0,0],[400,0,0],[400,0,60]],bows={0:[350,1,0]})
        keep=edge([300,0,0],[400,0,0])
        before=c.curves[keep].copy()
        info=refine(c,['a_R','b_R'],[(100,0,0)],steps=3,guard=1.25,weights={("a_R","b_R"):2.5})
        np.testing.assert_array_equal(c.curves[keep],before)
        self.assertGreater(info['max_adjustment'],0)
        for tag in ('a','b'):
            np.testing.assert_array_equal(c.parts[tag+'_R'][2]*[-1,1,1],c.parts[tag+'_L'][2])
        with self.assertRaises(ValueError):
            refine(c,['a_R','b_R'],[],protect=[('a_R','b_R')])


if __name__=='__main__':
    unittest.main()
