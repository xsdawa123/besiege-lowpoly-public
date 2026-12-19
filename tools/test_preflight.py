# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from windowcheck import check
from holdout import create,validate_protocol,read,write,digest

class Preflight(unittest.TestCase):
    def test_empty_and_valid(self):
        t=np.array([[[0,0,0],[1,0,0],[1,1,0]],[[0,0,0],[1,1,0],[0,1,0]]])
        c=dict(name='join',parts=[0],origin=[0,0,1],col=[1,0,0],row=[0,1,0],
               step=.02,size=[50,50],tolerance=.01,min_span=.025,
               channel=dict(columns=[[2,7],[10,15],[18,23]],max_error=.005))
        good=copy.deepcopy(c)
        data=check(t,np.array([0,0]),[c])
        self.assertEqual(c,good)
        for sign in (-1,1):
            v=check(t,np.array([0,0]),[dict(c,expected_eye=[0,0,sign])])
            self.assertEqual(bool(v[0]['errors']),sign>0)
            self.assertEqual(v[0]['eye_direction'],[0,0,-1])
        self.assertEqual([r['hits'] for r in data],[2500,10000])
        self.assertFalse(any(r['errors'] for r in data))
        for k,v in [('origin',[3,0,1]),('parts',[1]),('origin',[0,-.5,1])]:
            fail=check(t,np.array([0,0]),[dict(c,**{k:v})])
            self.assertTrue(all(row['errors'] for row in fail))
    def test_regression_with_global_improvement(self):
        from recheck import review
        def result(mean,small):
            return dict(seed='auto',step=.01,source_sha256='A',assignment_sha256='Z',mean=mean,
                        parts=[dict(name='cap',hits=500,mean=small,p95=small*3,median_source_minus_skin=[0.,0.,small]),
                               dict(name='hidden',hits=0)])
        a=result(.021,.001)
        b=result(.018,.007)
        issues=review(a,b)
        self.assertEqual(issues[0]['name'],'cap')
        self.assertEqual(issues[0]['risks'],['mean','tail','bias','resample'])
        self.assertEqual(issues[1]['risks'],['isolate'])
        b['seed']='changed'
        with self.assertRaises(ValueError):review(a,b)
    def test_protocol(self):
        with TemporaryDirectory() as wd:
            root=Path(wd)
            src=root/'source'
            src.write_bytes(b'first')
            reg=root/'regions.json'
            write(reg,{'part':[[0,0,0],[1,1,1]]})
            d=root/'test'
            create(src,reg,d)
            f=d/'protocol.json'
            original=digest(f)
            p=validate_protocol(src,f,original)
            self.assertEqual(len(p['seeds']),3)
            src.write_bytes(b'other')
            with self.assertRaises(ValueError):validate_protocol(src,f,original)
            src.write_bytes(b'first')
            p['regions']={}
            write(f,p)
            with self.assertRaises(ValueError):validate_protocol(src,f,original)
            with self.assertRaises(FileExistsError):create(src,reg,d)
if __name__=='__main__':unittest.main()
