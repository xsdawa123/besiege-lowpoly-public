"""Regression checks on a pair of independent synthetic shell walls."""
import unittest
import numpy as np
from types import SimpleNamespace
from hybridfit.codec import Spec
from arcfit import datum_gate

def pair(factor,shift,bulge):
    specs={}
    for side in [-1,1]:
        n=np.array([[1,0,0],[1,0,1],[1,1,1],[1,1,0]],float)
        m=(n+np.roll(n,-1,axis=0))*.5
        if side<0:m[0,1]+=bulge
        n=(n*[side,1,1]+shift)*factor
        m=(m*[side,1,1]+shift)*factor
        specs[side]=Spec(n,m,pos=n.mean(0),scale=[.001*factor]*3,thickness=10.)
    return SimpleNamespace(specs=specs,pos=[1],neg=[-1],mid=shift[0],f=factor,order=[0])

class TestDatum(unittest.TestCase):
    def test_mirrored_sag_between_level_endpoints(self):
        for factor in (1.,3.):
            for shift in ([0,0,0],[1.5,.3,-1]):
                for bulge in (0.,.08):
                    result={'issues':[]}
                    datum_gate(pair(factor,shift,bulge),dict(height=shift[1],max_error=.005),result)
                    self.assertEqual(bool(result['issues']),bool(bulge))

    def test_invalid_or_unregistered(self):
        r={'issues':[]}
        datum_gate(None,None,r)
        self.assertEqual(r,{'issues':[]})
        with self.assertRaises(ValueError):
            datum_gate(None,dict(height=np.nan,max_error=.01),r)

if __name__=='__main__':
    unittest.main()
