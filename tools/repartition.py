# Besiege LowPoly | Copyright (c) 2026 xsd
"""Re-cut an ordered strip of quadrilateral skins in control space.

All rail points are in machine space. Stations are supplied by the caller
from isolated reference sections; they need not be mirror symmetric.
"""
from dataclasses import replace
import numpy as np
from hybridfit.codec import checked, sample
from shared_edges import broken, network
from flowlines import orientation


def recess(profile, upper, lower, min_depth):
    """Measure a return between two lips in a frontmost depth scan, no gap bridging."""
    a = np.asarray(profile, float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(min_depth) or min_depth <= 0:
        raise ValueError('Expected transverse coordinate and outward depth')
    if not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError('Missing or unordered first hits')
    def peak(span):
        if np.shape(span)!=(2,) or not np.isfinite(span).all() or span[0]>span[1]:
            raise ValueError('Invalid lip extent')
        idx = np.flatnonzero((a[:, 0] >= span[0]) & (a[:, 0] <= span[1]))
        if not len(idx):
            raise ValueError('Lip outside scan')
        return idx[np.argmax(a[idx, 1])]
    i, j = sorted([peak(upper), peak(lower)])
    if j-i < 2 or min(upper[1], lower[1]) >= max(upper[0], lower[0]):
        raise ValueError('Indistinguishable lip windows')
    k = i+1+np.argmin(a[i+1:j, 1])
    depth = float(min(a[i, 1], a[j, 1])-a[k, 1])
    return dict(depth=depth, resolved=bool(depth >= min_depth),
                points=a[[i, k, j]].tolist())


def recut(specs, order, rails, sides=None, scales=None, verify=True):
    """One full-width strip per pair of rails. Side keys are (row, 1 or 3).
    Opposing rails must have the same direction. No resampled sub-edges.
    Preserve all previous exact incidences across the whole assembly on verify.
    """
    order = list(order)
    r = np.asarray(rails, float)
    if not order or len(set(order)) != len(order) or r.shape != (len(order)+1, 3, 3):
        raise ValueError('Expected one more three-point rail than distinct panels')
    if not np.isfinite(r).all():
        raise ValueError('Nonfinite rail')
    sides, scales = sides or {}, scales or {}
    if set(scales)-set(order) or set(sides)-{(j,k) for j in range(len(order)) for k in (1,3)}:
        raise ValueError('Unknown override')
    out = specs.copy()
    for j, key in enumerate(order):
        sp = specs[key]
        if len(sp.nodes) != 4:
            raise ValueError('Expected a quadrilateral')
        a, b = r[j:j+2]
        q = np.array([a[0], a[2], b[2], b[0]])
        m = (q+np.roll(q, -1, axis=0))*.5
        m[[0,2]] = [a[1], b[1]]
        for k in (1,3):
            if (j,k) in sides:
                m[k] = sides[j,k]
        scale = scales.get(key, sp.scale)
        if not np.isfinite(m).all() or not np.isfinite(scale).all():
            raise ValueError('Invalid overrides')
        out[key] = replace(sp, nodes=q, mids=m, scale=scale)
    if verify:
        validate(specs, out, order)
    return out


def validate(before, after, changed):
    if broken(before, after):
        raise ValueError('Lost shared edges')
    for key in changed:
        s = after[key]
        grid, mesh = checked(s), sample(s)
        if mesh.volume < 0:
            mesh.invert()
        if not mesh.is_volume or orientation(mesh, [grid.width,grid.height]):
            raise ValueError('Invalid folded panel '+key)
    return dict(before=len(network(before)), after=len(network(after)))

def troughs(src, dst, pitch):
    """Lock the two lips on each source section and score all persistent valleys.
    Invalid candidate hits cost a failure even if an adjacent groove survives.
    No pooling across opposing sides or sliding to another source feature.
    """
    from feature_returns import turns
    src, dst = np.asarray(src), np.asarray(dst)
    if src.shape != dst.shape or src.ndim != 2 or not np.isfinite(src).any() or not np.isfinite(pitch) or pitch<=0:
        raise ValueError('Expected aligned, nonempty scan arrays')
    rows = []
    for row, (a,b) in enumerate(zip(src, dst)):
        sequence = turns(a,pitch)
        for left, valley, right in zip(sequence,sequence[1:],sequence[2:]):
            if (left[1],valley[1],right[1]) != (1,-1,1):
                continue
            i,k,j = left[0],valley[0],right[0]
            if not np.isfinite(a[i:j+1]).all():
                continue
            radius = min((k-i)//2,(j-k)//2)
            if not radius:
                continue
            lo,hi = max(i-radius,0),min(j+radius+1,len(a))
            axis = pitch*np.arange(lo,hi)
            bounds = [(pitch*(p-radius),pitch*(p+radius)) for p in (i,j)]
            ref = recess(np.c_[axis,a[lo:hi]],*bounds,3*pitch) if np.isfinite(a[lo:hi]).all() else None
            if not ref or not ref['resolved']:
                continue
            entry = dict(row=row,index=k,reference=ref)
            rows.append(entry)
            if not np.isfinite(b[lo:hi]).all():
                entry.update(status='missing')
                continue
            hit = recess(np.c_[axis,b[lo:hi]],*bounds,3*pitch)
            delta = hit['depth']-ref['depth']
            offset = hit['points'][1][0]-ref['points'][1][0]
            state = ('flat' if not hit['resolved'] else
                     'shifted' if abs(offset)>2*pitch else
                     'depth' if abs(delta)>2*pitch else 'ok')
            entry.update(status=state,observed=hit,depth_delta=delta,offset=offset)
    return dict(rows=rows, detected=len(rows), coverage='observed' if rows else 'no paired lips', issues=sum(e['status']!='ok' for e in rows))


def review(source, models, windows):
    from relief_sections import sample as scan
    from hybridfit.ray import engine
    trees = [engine(m) for m in [source,*models]]
    data, flags = {}, {}
    for entry in windows:
        key, win = entry['name'],entry['window']
        if key in data:
            raise ValueError('Duplicate scan name')
        span = 2*source.scale+np.linalg.norm(source.centroid-np.asarray(win['center']))
        ref,*values = [scan(tree,win,span) for tree in trees]
        reports = [troughs(ref,x,win['width']/(ref.shape[1]-1)) for x in values]
        data[key] = dict(window=win,results=reports)
        if reports[-1]['issues']:
            flags[key] = reports[-1]['issues']
    return data,flags
