# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Audit manually proposed low-poly profiles BEFORE construction. Does not generate or edit vertices."""
import numpy as np
from hybridfit.tracks import segments

def loop(q):
    a=np.asarray(q,float)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all():
        raise ValueError('finite 2D contour expected')
    d=np.roll(a,-1,axis=0)-a
    h=np.linalg.norm(d,axis=1)
    if min(h)<=0:raise ValueError('omit duplicate corners and repeated endpoint')
    return a,d,h

def arc_stats(points):
    """Check a putative open arc independently of tessellation density and position."""
    q=np.asarray(points,float)
    if q.ndim!=2 or q.shape[1]!=2 or len(q)<4 or not np.isfinite(q).all():
        raise ValueError('need four or more finite 2D samples')
    step=np.diff(q,axis=0)
    if np.min(np.linalg.norm(step,axis=1))==0:raise ValueError('duplicate samples')
    x=q-q.mean(0)
    center,_,rank,_=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],(x*x).sum(1),rcond=None)
    if rank<3:raise ValueError('straight section')
    c=center[:2]+q.mean(0)
    r=np.linalg.norm(q-c,axis=1)
    angle=np.unwrap(np.arctan2(*(q-c).T[::-1]))
    a=np.diff(angle)
    return dict(center=c.tolist(),radius=float(r.mean()),max_radial_error=float(np.max(abs(r-r.mean()))),
                monotone=bool(np.all(a>=0) or np.all(a<=0)),turn_deg=float(np.degrees(angle[-1]-angle[0])))

def directed(src,dst,spacing):
    a,d,h=loop(src)
    b,e,l=loop(dst)
    count=np.ceil(h/spacing).astype(int)
    if sum(count)>500000:raise ValueError('check units or spacing')
    worst=0.
    for p,v,n in zip(a,d,count):
        for start in range(0,n,1024):
            u=np.arange(start,min(start+1024,n))/n
            rel=p+u[:,None,None]*v-b
            t=np.clip(np.sum(rel*e,axis=2)/(l*l),0,1)
            err=np.linalg.norm(rel-t[...,None]*e,axis=2).min(1)
            worst=max(worst,float(err.max()))
    return worst

def audit(source,proposal,width,spacing=None):
    """Bound the symmetric boundary error using the 1-Lipschitz distance function."""
    a,_,_=loop(source)
    b,_,_=loop(proposal)
    if spacing is None:spacing=width/24
    if spacing<=0 or not np.isfinite(spacing):raise ValueError('spacing must be positive')
    from shapely.geometry import LinearRing, Polygon
    for q in (a,b):
        if not LinearRing(q).is_simple:raise ValueError('self-intersection')
    inner=np.array([seg[2] for seg in segments(b,width)])
    if not LinearRing(inner).is_simple or not Polygon(b).contains(Polygon(inner)):
        raise ValueError('invalid inner contour')
    peak=max(directed(a,b,spacing),directed(b,a,spacing))
    return dict(pieces=len(b),sampled_peak=peak,upper_bound=peak+spacing/2,
                relative_to_thickness=(peak+spacing/2)/width)
