# Besiege LowPoly | Copyright (c) 2026 xsd
"""Opposing depth measurements on isolated layers in the same coordinate frame."""
import numpy as np

from hybridfit.ray import engine
from profile_evidence import first_hit


def _axis(v):
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1.e-10:
        raise ValueError('Expected a nonzero direction')
    return v/np.linalg.norm(v)


def envelope(mesh, points, axis, reach, tree=None):
    """Extremal heights along lines through points. Misses stay NaN.

    Choose reach to enclose the isolated layer. Multiple shells on one ray
    give the envelope, not a material thickness or collision proof.
    """
    p = np.asarray(points,float)
    v = _axis(axis)
    if (p.ndim<2 or p.shape[-1]!=3 or not p.size or not np.isfinite(p).all()
            or not 0 < reach < np.inf):
        raise ValueError('Invalid points or reach')
    tree = engine(mesh) if tree is None else tree
    def hit(sign):
        d = np.broadcast_to(sign*v,(p.size//3,3)).copy()
        r,_ = first_hit(mesh,tree,p.reshape(-1,3)-reach*d,d,p.shape[:-1])
        return np.where(r<=2*reach,(r-reach)*sign,np.nan)
    return hit(1),hit(-1)


def relief(base, overlay, points, axis, reach):
    """Compare separate layers. Positive clearance indicates a detached underside."""
    bottom,top = envelope(overlay,points,axis,reach)
    _,support = envelope(base,points,axis,reach)
    valid = np.isfinite(bottom+top+support)
    return dict(valid=valid, clearance=np.where(valid,bottom-support,np.nan),
                rise=np.where(valid,top-support,np.nan))


def leading_edge(mesh, stations, along, normal, offsets, reach):
    """Measured leading boundary and its near-edge height envelope.

    Stations are on a datum. Search from outside in using increasing offsets
    along the inward axis. First-cell hits and empty profiles are unbounded.
    """
    a,b = _axis(along),_axis(normal)
    s,t = np.asarray(stations,float),np.asarray(offsets,float)
    if (abs(a@b)>1.e-6 or s.ndim!=2 or s.shape[1]!=3 or t.ndim!=1 or len(t)<2
            or not np.isfinite(t).all() or not np.all(np.diff(t)>0)):
        raise ValueError('Need perpendicular axes and increasing samples')
    p = s[:,None,:]+t[None,:,None]*a
    lo,hi = envelope(mesh,p,b,reach)
    mask = np.isfinite(lo+hi)
    i = mask.argmax(1)
    ok = mask.any(1)&(i>0)
    j = np.arange(len(s)),i
    station = np.where(ok,.5*(t[i]+t[i-1]),np.nan)
    return dict(valid=ok, station=station, lower=np.where(ok,lo[j],np.nan),
                upper=np.where(ok,hi[j],np.nan), bottom=lo, top=hi, index=i)

def reseat(spec, direction, factor, steps=4):
    """Reduce uniform extrusion while keeping the selected visible sheet in place.

    Only for uniformly scaled, four-sided patches. Keep the thickness field,
    check the final error independently, and recheck supporting contacts.
    """
    from dataclasses import replace
    from hybridfit.surface import Surface
    from shell_sections import sheet
    d = _axis(direction)
    scale = np.asarray(spec.scale,float)
    if (not 0 < factor <= 1 or not isinstance(steps,int) or steps<1
            or scale.shape!=(3,) or not np.isfinite(scale).all()
            or np.min(scale)<=0 or np.ptp(scale)>1.e-8*np.max(scale)):
        raise ValueError('Need positive uniform scale and factor in (0,1]')
    original = Surface(spec)
    target,_ = sheet(original,d)
    pattern = [e.straight for e in original.edges]
    trial = replace(spec,scale=scale*factor)
    for _ in range(steps):
        surface = Surface(trial)
        current,w = sheet(surface,d)
        if current.shape != target.shape or [e.straight for e in surface.edges]!=pattern:
            raise ValueError('Sampling or edge type changed')
        delta = np.linalg.lstsq(w.reshape(-1,8),(target-current).reshape(-1,3),rcond=None)[0]
        delta[4:] += .5*(delta[:4]+np.roll(delta[:4],-1,axis=0))
        trial = replace(trial,nodes=np.array(trial.nodes)+delta[:4],mids=np.array(trial.mids)+delta[4:])
    surface = Surface(trial)
    final,_ = sheet(surface,d)
    if final.shape != target.shape or [e.straight for e in surface.edges]!=pattern:
        raise ValueError('Sampling or edge type changed')
    return trial, np.linalg.norm(final-target,axis=2)

def sections(mesh, stations, inward, normal, depths, heights, reach):
    """Cross-check an exposed edge from above and end-on.

    depths and heights are signed offsets in the local section frame. Return
    the first boundary per height as well as both faces at each depth. This
    keeps a recessed middle between two overhangs observable. The caller
    supplies isolated geometry and brackets both directions with reach.
    """
    h = np.asarray(heights,float)
    if (h.ndim!=1 or len(h)<3 or not np.isfinite(h).all() or not np.all(np.diff(h)>0)):
        raise ValueError('Need three or more increasing heights')
    edge = leading_edge(mesh,stations,inward,normal,depths,reach)
    p = np.asarray(stations,float)[:,None,:]+h[None,:,None]*_axis(normal)
    front,_ = envelope(mesh,p,inward,reach)
    edge['inset'] = front
    edge['end_valid'] = np.isfinite(front)
    return edge
