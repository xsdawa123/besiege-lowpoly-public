# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Fit design planes to selected mesh triangles. Axes and signs belong to the caller."""
import numpy as np
def surface(tri,hint,angle=7):
    u=np.asarray(hint,float);u/=np.linalg.norm(u)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    a=np.linalg.norm(n,axis=1)
    k=(n@u)>a*np.cos(np.deg2rad(angle))
    if not k.any():raise ValueError('No matching plane')
    n=n[k];a=a[k]
    unit=n/a[:,None]
    h=unit@u
    n=np.sum(n*h[:,None],axis=0);n/=np.linalg.norm(n)
    d=tri[k].mean(1)@n
    ix=np.argsort(d)
    offset=d[ix[np.searchsorted(np.cumsum(a[ix]),a.sum()/2)]]
    return np.r_[n,offset]
def meet(*planes):
    p=np.array(planes)
    if np.linalg.cond(p[:,:3])>1e4:raise ValueError('Non-unique intersection')
    return np.linalg.solve(p[:,:3],p[:,3])
def section_sweep(side,front,axis,amount):
    d=np.cross(side[:3],front[:3])
    if abs(d[axis])<1e-5:raise ValueError('Grazing extrusion')
    return d*amount/d[axis]
def spans(rows,axis=0):
    """Match parallel plate runs by overlap. Keep the intersection of occupied spans."""
    seq=[]
    for row in rows:
        bands=sorted((p[...,axis].min(),p[...,axis].max()) for p in row)
        if not seq:seq=bands;continue
        for l,r in bands:
            matches=[i for i,(a,b) in enumerate(seq) if min(r,b)-max(l,a)>.5*min(b-a,r-l)]
            if len(matches)!=1:raise ValueError('Split or ambiguous plate')
            i=matches[0];a,b=seq[i];seq[i]=max(a,l),min(b,r)
    return seq
