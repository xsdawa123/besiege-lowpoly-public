# Besiege LowPoly | Copyright (c) 2026 xsd
"""Make one ID73 cylinder from its actual two end centres in source coordinates."""
import numpy as np
from .codec import controls,checked,sample

def cylinder(a,b,radius,factor):
    a,b=np.asarray([a,b],float)
    if a.shape!=(3,) or not np.isfinite([*a,*b,radius,factor]).all() or min(radius,factor)<=0:
        raise ValueError('Expected finite endpoints, radius and factor')
    length=np.linalg.norm(b-a)
    if length<=0:raise ValueError('Coincident endpoints')
    n=(b-a)/length
    e=np.cross(n,np.eye(3)[np.argmin(abs(n))])
    e/=np.linalg.norm(e)
    t=np.arange(8)[:,None]*np.pi/4
    mid=(a+b)*.5
    points=(mid+radius*(np.cos(t)*e+np.sin(t)*np.cross(n,e)))*factor
    sp=controls(points[::2],(b-a)*(.5*factor),points[1::2])
    checked(sp)
    depth=(sample(sp,factor).vertices-a)@n
    if not np.allclose([depth.min(),depth.max()],[0,length],atol=1.e-5*max(1/factor,length,radius),rtol=0):
        raise ValueError('Axial span changed during replay')
    return sp
