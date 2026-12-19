# Besiege LowPoly | xsd
"""Measure an isolated, recessed central boss along a declared axis."""
import numpy as np
from hybridfit.ray import cast
from section_guard import directions


def depth_map(tree, spec, phase=0.):
    radius = float(spec['radius'])
    z, rad = directions(spec['axis'], spec.get('rays', 128), phase)
    center = np.asarray(spec['center'], float)
    if not np.isfinite(radius) or radius <= 0 or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Bad sampling disk')
    rings = (np.arange(64)+.5)*radius/64
    origins = (center + rings[:,None,None]*rad + radius*z).reshape(-1,3)
    hits = cast(tree, origins, np.broadcast_to(-z, origins.shape).copy())
    return rings, ((center-hits)@z).reshape(len(rings),-1)


def measure(tree, spec):
    # Require a distinct central plateau and a deeper continuous seat.
    rings, depth = depth_map(tree, spec)
    if not np.isfinite(depth).all():
        raise ValueError('Open recess. Measure the opening separately.')
    med = np.median(depth, axis=1)
    gap = np.median(med[-8:])-np.median(med[:4])
    if gap <= max(np.ptp(med[-8:]), np.ptp(med[:4]), 0):
        raise ValueError('No stable positive relief')
    target = np.median(med[:4])+gap/2
    ii = np.flatnonzero(med >= target)
    if not len(ii) or ii[0] < 4 or np.any(med[ii[0]:] < target):
        raise ValueError('Multiple shoulders require a separate model')
    i = int(ii[0])
    edge = float(np.mean(rings[i-1:i+1]))
    top = float(np.median(med[:i]))
    seat = float(np.median(med[i:]))
    if top < 0 or not top < seat:
        raise ValueError('Check the axis and the datum')
    return dict(radius=edge, front=top, seat=seat)



def backing(wall_tree, view, rear_depth, seat_depth, old_radius, thickness, clearance, min_radius, overlap):
    """Suggest a common straight backing inside a measured through shell.

    The datum faces outward, distances increase towards the back. This only
    bounds the outside. Verify the as-built inner wall, contacts and escape
    rays separately. Never span joints or close a real through passage.
    """
    from section_guard import sample
    args = (rear_depth,seat_depth,old_radius,thickness,clearance,min_radius,overlap)
    if (not np.isfinite(args).all() or not rear_depth > seat_depth > 0 or
            not 0 < clearance < thickness or not 0 < min_radius <= old_radius or
            not 0 < overlap < thickness):
        raise ValueError('Invalid axial fit interval')
    spec = dict(view, stations=np.linspace(-rear_depth,-seat_depth,150).tolist())
    rr = sample(wall_tree, spec, 0.)
    if not np.isfinite(rr).all():
        raise ValueError('Open shell. Inspect the individual strips.')
    lower = np.minimum.accumulate(rr.min(axis=1)[::-1])[::-1]
    upper = rr.max(axis=1)
    limit = min(old_radius,lower[-1])
    # Pick the deepest contact keeping clearance outside. Exclude designs
    # whose backing floats free of the shell even at the tightest section.
    if limit >= min_radius:
        for i, depth in enumerate(spec['stations']):
            low = upper[i]-thickness+overlap
            for radius in np.linspace(min_radius,limit,80):
                if low <= radius < lower[i]-clearance:
                    return dict(radius=float(radius), depth=float(-depth))
    raise ValueError('No common backing fits the requested interval')
