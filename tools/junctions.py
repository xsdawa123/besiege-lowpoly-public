# Besiege LowPoly | Copyright (c) 2026 xsd
"""Measure the *assembled* skin across a joint, including parts in neither panel."""
import numpy as np
from hybridfit.ray import cast, engine


def vector(row, key):
    p = np.asarray(row[key], float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('Invalid sweep vector ' + key)
    return p


def bends(depths, pitch, span, axis):
    """Excess cross-section turn over the reference at the same three points."""
    def turn(d):
        line = np.moveaxis(d, axis, 0)
        slopes = np.arctan2(line[span:] - line[:-span], pitch * span)
        return np.degrees(np.abs(slopes[span:] - slopes[:-span]))
    result = np.full_like(depths[0], np.nan)
    np.moveaxis(result, axis, 0)[span:-span] = np.maximum(0, turn(depths[1]) - turn(depths[0]))
    return result


def sweeps(source, candidate, rows):
    if not rows:
        return []
    if len(set(q['name'] for q in rows)) != len(rows):
        raise ValueError('Repeated sweep name')
    trees = [engine(mesh) for mesh in (source, candidate)]
    results = []
    for q in rows:
        base, u, v, ray = [vector(q, key) for key in ('origin','along','across','ray')]
        axes = np.stack([u,v,ray])
        lengths = np.linalg.norm(axes,axis=1)
        if min(lengths)<=0 or not np.isfinite(lengths).all():
            raise ValueError('Empty sweep')
        axes /= lengths[:,None]
        if not np.allclose(axes@axes.T, np.eye(3), atol=1e-6):
            raise ValueError('Sweep axes must be orthogonal')
        shape = q['samples']
        if len(shape)!=2 or not all(type(n) is int and n>=3 for n in shape) or shape[0]*shape[1]>2000000:
            raise ValueError('Bad sweep resolution')
        limits = {k:float(q[k]) for k in ('limit','step')}
        if not all(np.isfinite(w) and w>0 for w in limits.values()):
            raise ValueError('Bad sweep tolerance')
        span = q.get('span', 1)
        if type(span) is not int or span < 1 or 2*span >= min(shape):
            raise ValueError('Invalid half-span')
        angle = float(q.get('bend_deg', 180))
        if not (0 < angle <= 180):
            raise ValueError('Invalid bend tolerance')
        # Include endpoints, sample both sides of the nominated interface.
        a,b = [np.linspace(0,1,n) for n in shape]
        origins = (base+a[:,None,None]*u+b[None,:,None]*v).reshape(-1,3)
        dirs = np.broadcast_to(axes[2],origins.shape).copy()
        depths = [np.sum((cast(t,origins,dirs)-origins)*dirs,axis=1).reshape(shape) for t in trees]
        good = [np.isfinite(d)&(d>=0)&(d<=lengths[2]) for d in depths]
        if not np.all(good[0]):
            raise ValueError('Sweep crosses a real opening or misses source: '+q['name'])
        error = np.where(good[1],depths[1]-depths[0],np.nan)
        missing = int((~good[1]).sum())
        def worst(values):
            if not np.isfinite(values).any():
                return None
            i,j = np.unravel_index(np.nanargmax(abs(values)),values.shape)
            return dict(value=float(abs(values[i,j])),point=base+u*a[i]+v*b[j]+axes[2]*depths[0][i,j])
        peak = worst(error)
        steps = [worst(np.diff(error,axis=k)) for k in range(2)]
        sections = [np.where(mask, d, np.nan) for d,mask in zip(depths,good)]
        turns = []
        for k in range(2):
            values = bends(sections, lengths[k]/(shape[k]-1), span, k)
            change = worst(values)
            if change is not None:
                change['p95'] = float(np.nanquantile(values, .95))
            turns.append(change)
        failed = (any(v is None or v['value'] > angle for v in turns) or missing>0 or peak is None or peak['value']>limits['limit'] or
                  any(s is None or s['value']>limits['step'] for s in steps))
        results.append(dict(name=q['name'], count=len(origins), missed=missing,
                            mean=float(np.nanmean(abs(error))) if peak else None,
                            p95=float(np.nanquantile(abs(error),.95)) if peak else None,
                            span=span, bend_along=turns[0], bend_across=turns[1],
                            peak=peak, along=steps[0], across=steps[1], failed=failed))
    return results
