# Besiege LowPoly | Copyright (c) 2026 xsd
"""Project a short outer rim onto a longer neighbour, including T junctions.

Call only for confirmed adjacent sheets. Recompute on every SectionFit iteration
and again after export. Report uncovered samples even when no fit is possible.
"""
import numpy as np
from rail_fit import length, unit
from shell_sections import border


def project(points, line):
    """Closest location on the actual piecewise-linear rail, in grid coordinates."""
    points, line = np.asarray(points, float), np.asarray(line, float)
    if (points.ndim != 2 or line.ndim != 2 or points.shape[1] != 3 or line.shape[1] != 3
            or not len(points) or len(line) < 2 or not np.isfinite(points).all()
            or not np.isfinite(line).all()):
        raise ValueError('Invalid rail geometry')
    v = np.diff(line, axis=0)
    den = (v*v).sum(1)
    if np.any(den <= 1.e-18):
        raise ValueError('Collapsed rail segment')
    d = points[:, None] - line[:-1]
    q = np.clip((d*v).sum(2)/den, 0., 1.)
    dist = length(d-q[..., None]*v)
    j = dist.argmin(1)
    ids = np.arange(len(j)), j
    return (j+q[ids])/len(v), dist[ids]


def register(fit, short, long, reach, overlap, smooth=0., weight=1., samples=19, apply=True):
    """Measure step, signed coverage and tangent break. Units match fit.data.

    The first rim is fully sampled. Split a many-to-one joint into one call
    per short edge. Normals are compared across, not along, the visible join.
    """
    k,e = short
    l,f = long
    if (k == l or e not in range(4) or f not in range(4)
            or not 0 < overlap < reach < np.inf or not 0 <= smooth < np.inf
            or not 0 < weight < np.inf or not isinstance(samples,int) or samples < 3):
        raise ValueError('Invalid registration')
    t = np.linspace(0.,1.,samples)
    p,u,a,ua,x = border(fit.data[k],e,t)
    line = np.rot90(fit.data[l][0],f)[0]
    v,dist = project(p,line)
    q,w,b,wb,y = border(fit.data[l],f,v)
    tangent = unit(np.gradient(p,axis=0))
    n = unit(np.cross(tangent,x-y))
    across = np.cross(n,tangent)
    dot = lambda a,b: (a*b).sum(1)
    valid = (dist <= reach) & (dot(x,y)<-.15) & (length(n)>.99)
    rise = dot(p-q,n)
    cover = dot(p-q,across)
    h = dot(p-a,across)
    g = dot(b-q,across)
    valid &= (h>1.e-9)&(g>1.e-9)
    angle = np.abs(np.arctan2(dot(p-a,n),h)-np.arctan2(dot(b-q,n),g))
    if apply:
        if not valid.all() or not (np.all(np.diff(v)>=-1e-6) or np.all(np.diff(v)<=1e-6)) or np.ptp(v)<1e-6:
            raise ValueError(f'Check rim pairing or reach for {short}, {long}')
        terms = [(k,u),(l,-w)]
        fit.equation(terms,n,-rise,3.*weight)
        fit.equation(terms,across,overlap-cover,weight*np.where(cover<overlap,2.,.72))
        if smooth:
            # Slope residual in length units, limited by the narrower adjacent strip.
            r = np.minimum(h,g)
            c,d = r/h,r/g
            fit.equation([(k,(ua-u)*c[:,None]),(l,(wb-w)*d[:,None])],n,
                         dot(p-a,n)*c + dot(q-b,n)*d,smooth*weight)
    return dict(valid=valid, station=v, distance=dist, step=rise, overlap=cover,
                degrees=np.degrees(angle))

def refine(residual, parameters, step, iterations=6, fraction=.72):
    """Small local least-squares corrections using a resampled shell.

    residual(delta) must rebuild the actual surface, return fixed-length
    residuals including anchors, and reject invalid grid/topology changes.
    Keep the starting candidate for independent assembly checks.
    """
    x = np.array(parameters, dtype=float, copy=True)
    if (x.ndim!=1 or not x.size or not np.isfinite(x).all() or not 0<step<np.inf
            or not isinstance(iterations,int) or iterations<1 or not 0<fraction<=1):
        raise ValueError('Invalid refinement')
    def evaluate(p):
        value = np.asarray(residual(p),float)
        if value.ndim!=1 or not value.size or not np.isfinite(value).all():
            raise ValueError('Invalid residuals')
        return value
    samples = np.eye(len(x))*step
    current = evaluate(x)
    for _ in range(iterations):
        def difference(v):
            a,b = evaluate(x+v),evaluate(x-v)
            if a.shape != current.shape or b.shape != current.shape:
                raise ValueError('Residual count changed')
            return (a-b)/(2*step)
        jac = np.stack([difference(v) for v in samples],axis=1)
        trial = x - fraction*np.linalg.lstsq(jac,current,rcond=None)[0]
        updated = evaluate(trial)
        if updated.shape != current.shape:
            raise ValueError('Residual count changed')
        if np.linalg.norm(updated)>=np.linalg.norm(current):
            break
        current,x = updated,trial
    return x
