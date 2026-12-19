# Besiege LowPoly | Copyright (c) 2026 xsd
"""Source-framed, two-scale local depth evidence. Coordinates are source units."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from autoview import frame, select, unit
from hybridfit.ray import engine
from hybridfit.codec import dump
from optics import raw_mesh
from parts import digest


def cameras(src, pixels, key):
    """Do not let an oversized candidate shift or coarsen the reference sampling."""
    if pixels < 96:
        raise ValueError('Use at least 96 pixels')
    tri = src.triangles
    axes, warnings = frame(tri)
    rays = np.vstack((axes, select(tri, axes, key, count=2)))
    views = []
    for axis in rays:
        for eye in (axis, -axis):
            right = unit(np.cross(axes[np.argmin(abs(axes @ eye))], eye))
            up = np.cross(eye, right)
            basis = np.stack((right, up, eye))
            p = src.vertices @ basis.T
            span = np.ptp(p, axis=0)
            step = max(span[:2]) / (pixels-6)
            if step <= 0:
                raise ValueError('Degenerate reference projection')
            w, h = np.ceil(span[:2]/step).astype(int) + 6
            center = ((p.min(0)+p.max(0))*.5) @ basis
            u, v = np.meshgrid(np.arange(w)-(w-1)/2, (h-1)/2-np.arange(h))
            origin = center + src.scale*1.5*eye
            origins = origin + step*(u[..., None]*right + v[..., None]*up)
            views.append((eye, origins, step))
    return views, warnings


def relief(depth, radius, step):
    """Signed sag relative to an opposite pair. Ignore silhouettes and deep occluders."""
    finite = np.isfinite(depth)
    result = np.full(depth.shape, np.nan)
    for axis in (0, 1):
        a, b = (np.roll(depth, i, axis) for i in (radius, -radius))
        valid = finite & np.isfinite(a) & np.isfinite(b)
        cut = np.arange(depth.shape[axis])
        valid &= ((cut >= radius) & (cut < len(cut)-radius)).reshape(
            (-1, 1) if axis == 0 else (1, -1))
        valid &= np.maximum(abs(a-depth), abs(b-depth)) < 3*radius*step
        sag = depth-(a+b)*.5
        best = valid & (~np.isfinite(result) | (abs(sag) > abs(result)))
        result[best] = sag[best]
    return result


def tiles(ref, new, origin, eye, step, span, pixels):
    # Positive delta means the candidate protrudes toward this camera.
    from scipy.ndimage import minimum_filter, maximum_filter
    delta = ref-new
    hit, other = np.isfinite(ref), np.isfinite(new)
    both = hit & other
    size = max(10, round(pixels/12))
    tol = max(span*.0025, step*.65)
    support = max(4, int(np.ceil(size*size*.018)))
    radius_limit = step*1.25
    # Distinguish persistent differences from a one-pixel displacement of
    # a silhouette, tessellated circle, or a foreground/background transition.
    def levels(z):
        low = minimum_filter(np.where(np.isfinite(z), z, np.inf), size=3)
        high = maximum_filter(np.where(np.isfinite(z), z, -np.inf), size=3)
        return low, high
    def distance_to_band(z, bounds):
        lo, hi = bounds
        return np.maximum(z-hi, lo-z)
    old_band, new_band = levels(ref), levels(new)
    stable = np.maximum(distance_to_band(new, old_band),
                        distance_to_band(ref, new_band)) > tol
    stable &= minimum_filter(both, size=3)
    area = {'missing': hit & ~np.isfinite(new_band[0]),
            'filled': other & ~np.isfinite(old_band[0])}
    signals = {}
    for radius in (max(2, size//5), max(4, size//2)):
        a = relief(ref, radius, step)
        b = a if new is ref else relief(new, radius, step)
        # Compare signed profile changes, including sign reversals.
        sign = np.sign(a)
        lost = np.minimum(abs(a), (a-b)*sign)
        extra = np.minimum(abs(b), (b-a)*np.sign(b))
        for label, arr in [('reference',abs(a)), ('lost',lost), ('invented',extra)]:
            signals[label] = np.fmax(signals.get(label, np.nan), arr)
    signals.update(near=delta, far=-delta)
    out = []
    for y in range(0,len(ref),size):
        for x in range(0,ref.shape[1],size):
            block = np.s_[y:y+size, x:x+size]
            if not (hit[block] | other[block]).any():
                continue
            valid = both[block]
            row = dict(pixel=[x,y], source=int(hit[block].sum()), common=int(valid.sum()),
                       missing=int((hit[block] & ~other[block]).sum()),
                       filled=int((~hit[block] & other[block]).sum()))
            if valid.any():
                err = abs(delta[block][valid])
                row.update(mean=float(err.mean()), p95=float(np.quantile(err,.95)))
            reasons = [tag for tag, mask in area.items() if mask[block].sum() >= support]
            for tag, arr in signals.items():
                data = arr[block]
                mask = np.isfinite(data) & (data > tol)
                count = int(mask.sum())
                if not count:
                    continue
                i, j = np.unravel_index(np.where(mask,data,-np.inf).argmax(), mask.shape)
                pos = (y+i, x+j)
                at = origin[pos]-eye*ref[pos]
                row[tag] = dict(count=count, peak=float(data[i,j]), xyz=at.tolist())
                # Store every deviation. Escalate spatially supported differences
                # that persist beyond a single sample of the reference grid.
                significant = np.count_nonzero((data > max(1.5*tol, radius_limit)) & stable[block])
                row[tag]['strong'] = int(significant)
                if tag != 'reference' and significant >= support:
                    reasons.append(tag)
            row['review'] = reasons
            out.append(row)
    priority = []
    for label in ('reference','lost','invented','missing','filled','near','far'):
        choices = [r for r in out if label in r['review'] or
                   (label == 'reference' and label in r)]
        if not choices:
            continue
        def score(r):
            val = r[label]
            if isinstance(val, int):
                return val
            return val['count'] * min(4.,val['peak']/tol)
        row = max(choices,key=score)
        priority.append(dict(kind=label,pixel=row['pixel'],evidence=row[label]))
    return dict(tile_size=size, tolerance=tol, strong_threshold=max(1.5*tol,radius_limit),
                support=support, rows=out, priority=priority)


def first_hits(tree, origins, direction, shape):
    pts, ray_id, face_id = tree.intersects_location(origins, direction, multiple_hits=False)
    depth = np.full(len(origins), np.nan)
    faces = np.full(len(origins), -1, dtype=int)
    depth[ray_id] = ((pts-origins[ray_id])*direction[ray_id]).sum(1)
    faces[ray_id] = face_id
    return depth.reshape(shape), faces.reshape(shape)


def exposure(view, faces, grid, eye, ref, ownership, rules):
    """Attribute visible faces, including accurate-depth substitutions, to their owners."""
    src_ids, src_names, model_ids, model_names = ownership
    x, y = faces
    src = np.where(x >= 0,src_ids[x],-1)
    dst = np.where(y >= 0,model_ids[y],-1)
    width = view['tile_size']
    for row in view['rows']:
        u,v = row['pixel']
        mask = dst[v:v+width,u:u+width].ravel()
        row['owners'] = {model_names[k]:int(n) for k,n in Counter(mask).items() if k>=0}
    found = []
    for rule in rules:
        ids = [model_names.index(k) for k in rule['parts']]
        region = src_names.index(rule['source'])
        match = (src == region) & np.isin(dst,ids)
        for k in np.unique(dst[match]):
            selected = match & (dst == k)
            i,j = np.argwhere(selected)[0]
            found.append(dict(source=src_names[region],part=model_names[k],
                              hits=int(selected.sum()),xyz=(grid[i,j]-eye*ref[i,j]).tolist()))
    view['occlusion'] = found
    return sum(item['hits'] for item in found)


def scan(src, dst=None, pixels=240, key='review', ownership=None, rules=()):
    if rules and ownership is None:
        raise ValueError('Occlusion checks require source and candidate face assignments')
    if ownership is not None:
        a,n,b,m = ownership
        for ids, names, mesh in [(a,n,src),(b,m,dst)]:
            if mesh is None or len(ids)!=len(mesh.faces) or min(ids)<0 or max(ids)>=len(names):
                raise ValueError('Invalid face assignment')
        for rule in rules:
            if (rule['source'] not in n or not rule['parts'] or set(rule['parts'])-set(m)):
                raise ValueError('Unknown occlusion assignment')
    views, warnings = cameras(src, pixels, key)
    trees = [engine(m) for m in (src,dst) if m is not None]
    report = dict(version=1, seed=key, pixels=pixels, warnings=warnings, views=[],
                  stage='reference' if dst is None else 'compare')
    from profile_evidence import evidence
    risks = occluded = profile_cuts = 0
    for eye, grid, step in views:
        o = grid.reshape(-1,3)
        d = np.broadcast_to(-eye, o.shape).copy()
        depths, faces = zip(*(first_hits(t,o,d,grid.shape[:2]) for t in trees))
        if not np.isfinite(depths[0]).any():
            warnings.append('No source samples in view '+str(len(report['views'])))
        view = tiles(depths[0], depths[-1], grid, eye, step, src.scale, pixels)
        view.update(eye=eye.tolist(), step=float(step), shape=list(grid.shape[:2]),
                    first_origin=grid[0,0].tolist(), dx=(grid[0,1]-grid[0,0]).tolist(),
                    dy=(grid[1,0]-grid[0,0]).tolist())
        if dst is None:
            view['rows'] = [{k:r[k] for k in ('pixel','source','reference') if k in r}
                            for r in view['rows']]
        else:
            if ownership is not None:
                occluded += exposure(view,faces,grid,eye,depths[0],ownership,rules)
            profile = evidence(depths[0],depths[-1],grid,eye,step,src.scale,faces,ownership)
            view['profile'] = profile
            profile_cuts += len(profile['cuts'])
            risks += sum(bool(r['review']) for r in view['rows'])
        report['views'].append(view)
    report['interior_cuts'] = profile_cuts
    report['occluded_samples'] = occluded
    report['flagged_tiles'] = risks
    report['status'] = 'reference' if dst is None else (
        'review' if risks or occluded or profile_cuts or any('No source' in w for w in warnings) else 'no_trigger')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--pixels', type=int, default=240)
    parser.add_argument('--seed', default='review')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    candidate = None
    if args.model:
        import trimesh as tr
        candidate = tr.load(args.model, force='mesh', process=False)
    report = scan(raw_mesh(args.project), candidate, args.pixels, args.seed)
    report.update(source=digest(args.project/'input/mesh.npz'),
                  model=digest(args.model) if args.model else None)
    dump(args.output,report)
    print(report['status'],report['flagged_tiles'])
    if report['status']=='review':
        raise SystemExit(2)
