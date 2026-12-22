"""Offline shoulder regressions with synthetic sections and a rotated BSG panel."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from coach import Car, edge
from polish import refine
from preview import read_mesh, unit
from shoulder_review import field, follow, check, guide
from flow_review import inspect


class Shoulder(unittest.TestCase):
    def track(self,mirrored=False,mode='ok'):
        yy,xx=np.indices((125,35))
        sign=-1 if mirrored else 1
        def synthetic(where):
            t=np.radians(np.where(where,47.,18.))
            n=np.stack([0*t,np.cos(t),sign*np.sin(t)],axis=-1)
            return field((xx*0,n,xx*0),np.ones(1,bool),sign,3,800.)
        ref=synthetic(yy>=60)
        dst=synthetic(yy>=61)
        if mode=='gap':dst[:,10:17]=0
        if mode=='wrong':dst=synthetic(yy<60)
        if mode=='far':dst=synthetic(yy>=80)
        if mode=='round':ref*=0
        *_,need,found=follow(ref,dst,np.arange(35),np.arange(25,100),5,9)
        return check(need,found,np.ones_like(need),True,[])

    def test_mirror_and_loss(self):
        for mirror in [False,True]:
            for mode in ['gap','wrong','far']:
                self.assertEqual(self.track(mirror,mode),'返修')
            self.assertEqual(self.track(mirror),'未触发')
            self.assertEqual(self.track(mirror,'round'),'待核')

    def test_jump_and_missing_evidence(self):
        good=np.ones(35,bool)
        self.assertEqual(check(good,good,good,True,[{'pair':[0,1]}]),'返修')
        self.assertEqual(check(good,good,good,False,[]),'待核')
        self.assertEqual(check(good,good,~good,True,[]),'待核')

    def test_guide(self):
        t=np.arange(35)
        a=np.stack([890-t,950-.3*(t-17)**2,t*40],axis=1)
        g=guide(a)
        np.testing.assert_allclose(g['anchors'],a[::17])
        self.assertEqual(len(g['mids']),2)
        self.assertIsNone(guide(a[:4]))

    def test_fit_keeps_ridge(self):
        car=Car(2.5)
        z=np.arange(3)*550
        inner=np.column_stack([z*0+770,z*0+990,z])
        ridge=inner+[140,-40,0]
        outer=ridge+[100,-34,0]
        tags,pairs=car.shoulder('fender',inner,ridge,outer,mids={(1,0):[910,957,275]})
        self.assertEqual(len(car.parts),8)
        orig=car.curves[edge(*ridge[:2])].copy()
        result=refine(car,tags,list(outer),protect=pairs,shoulder_angles=dict.fromkeys(pairs,[26,20]),
                      reg=.08,limit=27,steps=4)
        self.assertGreater(result['max_adjustment'],1)
        np.testing.assert_array_equal(car.curves[edge(*ridge[:2])],orig)
        adjusted=car.parts[tags[1]][2][1]
        self.assertGreater(np.degrees(np.arctan2(950-adjusted[1],adjusted[0]-910)),25)
        for tag in tags:
            np.testing.assert_array_equal(car.parts[tag][2]*[-1,1,1],car.parts[tag[:-1]+'L'][2])
        with self.assertRaises(ValueError):
            refine(car,tags,list(outer),shoulder_angles={(tags[0],tags[-1]):30})
        with self.assertRaises(ValueError):
            car.shoulder('invalid',inner,ridge[::-1],outer)

    def test_flow_report_includes_both_sides(self):
        # Empty crop still needs readable tiles and a pending review, never a pass.
        p=np.zeros((1,3,3))+1e6
        mesh=(p,p,np.array([0]))
        entries=[]
        with tempfile.TemporaryDirectory() as d:
            r=SimpleNamespace(cfg={},w=950,r=400,h=1200,ground=0,rear=1700,
                src=mesh,dst=mesh,walls=np.array([False]),body=np.array([True]),
                paint=np.array([True]),automatic=True,out=Path(d),
                record=lambda *args: entries.append(args))
            with patch('flow_review.board') as flow,patch('shoulder_review.board') as shoulders:
                inspect(r)
            self.assertEqual([row[1] for row in entries],['R','L','R','L'])
            self.assertTrue(all(row[2]=='待核' for row in entries))
            self.assertEqual((flow.call_count,shoulders.call_count),(2,2))

    def test_block_normals_in_machine_space(self):
        car=Car(2)
        car.panel('roof',[[0,0,0],[250,20,0],[250,20,1000],[0,0,1000]])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'tilted.bsg'
            car.save(path,2)
            tree=ET.parse(path)
            block=tree.find(".//Block[@id='73']/Transform")
            block.find('Rotation').attrib.update(x='0.70710678',w='0.70710678')
            block.find('Scale').attrib.update(z='0.17',y='0.08')
            tree.write(path)
            p,n,_=read_mesh(path)
            expected=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
            self.assertGreater((expected*n[:,0]).sum(1).min(),.998)

if __name__=='__main__':
    unittest.main()
