# Besiege LowPoly | Copyright (c) 2026 xsd
"""Paired profiles of isolated openings and assembled backing. Distances in source units."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def intervals(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return bounds.reshape(-1, 2)


def compare_slots(src_open, dst_open, src_hit, dst_hit, step):
    """Sample strictly inside a common ROI with a solid margin at both ends.
    True in open arrays means no isolated hit. True in hit arrays means assembled hit.
    """
    ref, cur, a, b = arrays = [np.asarray(v) for v in (src_open, dst_open, src_hit, dst_hit)]
    if (not np.isfinite(step) or step <= 0 or not ref.size or
            any(v.dtype.kind != 'b' or v.ndim != 1 or v.shape != ref.shape for v in arrays)):
        raise ValueError('Need four aligned boolean profiles and positive sample pitch')
    if np.any((~ref & ~a) | (~cur & ~b)):
        raise ValueError('Isolated surface missing from assembly')
    first, second = intervals(ref), intervals(cur)
    x, y = first[:, None, :], second[None, :, :]
    overlap = np.maximum(0, np.minimum(x[...,1], y[...,1])-np.maximum(x[...,0], y[...,0]))
    iou = overlap / (np.maximum(x[...,1], y[...,1])-np.minimum(x[...,0], y[...,0]))
    # A merged aperture must never get credit for several distinct openings.
    score = iou + (iou > 0) * (min(iou.shape)+1)
    pairs = []
    for i,j in zip(*linear_sum_assignment(-score)):
        if not overlap[i,j]:
            continue
        left,right = first[i],second[j]
        pairs.append(dict(src=int(i), dst=int(j), iou=float(iou[i,j]),
                          shift=float(step*(right.mean()-left.mean())),
                          width_delta=float(step*(np.diff(right)-np.diff(left))[0])))
    def unmatched(rows, key):
        return sorted(set(range(len(rows))) - {p[key] for p in pairs})
    return dict(src=(first*step).tolist(), dst=(second*step).tolist(), pairs=pairs,
                missing=unmatched(first,'src'), extra=unmatched(second,'dst'),
                clipped=bool((ref|cur)[[0,-1]].any()),
                backing_changed=int(np.sum(ref & cur & (a!=b))),
                blocked=int(np.sum(ref & ~cur)), new_void=int(np.sum(cur & ~ref)))


def step_profile(samples, step, rise):
    """Signed adjacent height jumps. Missing hits break the profile, never bridge apertures."""
    v = np.asarray(samples, float)
    if v.ndim!=1 or len(v)<2 or not np.isfinite([step,rise]).all() or min(step,rise)<=0:
        raise ValueError('Need height vector and positive pitch and jump')
    with np.errstate(invalid='ignore'):
        d = np.diff(v)
    rows = []
    for sign in (-1,1):
        for l,r in intervals(np.isfinite(d) & (sign*d>=rise)):
            rows.append(dict(position=float((l+r)*step/2), rise=float(v[r]-v[l])))
    return sorted(rows, key=lambda row:row['position'])
