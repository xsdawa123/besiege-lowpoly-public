# Besiege LowPoly | Copyright (c) 2026 xsd
"""Suggest edge offsets for explicitly verified, mirror-symmetric curved seams."""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from hybridfit.codec import Spec, checked, dump, load
from seams import boundary


def suggest(record, index, side, plane, margin=0.0):
    """plane is [nx,ny,nz,d] with dot(unit_normal, point) = d in machine units."""
    spec = deepcopy(record['spec'])
    skin = checked(Spec(**spec))
    normal = np.asarray(plane[:3], dtype=float)
    if (not skin.quad or index not in range(4) or side not in (-1, 1)
            or not np.isfinite(plane).all() or not np.isclose(np.linalg.norm(normal), 1.)
            or not np.isfinite(margin) or margin < 0):
        raise ValueError('Need a quad, edge index, face sign and unit plane')
    nodes, mids = np.array(spec['nodes'], float), np.array(spec['mids'], float)
    end = (index+1) % 4
    controls = np.array([nodes[index], mids[index], nodes[end]])
    other = nodes[[(index+2)%4, (index+3)%4]] @ normal - plane[3]
    if np.min(other) <= 0:
        raise ValueError('Plane normal must point into the selected half')
    limit = float(np.linalg.norm(skin.linear.T @ normal)*skin.h)
    if max(abs(controls @ normal - plane[3])) > limit or margin >= limit:
        raise ValueError('Edge outside thickness allowance')
    if skin.edges[index].straight:
        raise ValueError('For a straight edge use the linear construction')

    def evaluate(x):
        updated = controls + x[:, None]*normal
        nodes[index], mids[index], nodes[end] = updated
        probe = checked(Spec(**dict(spec, nodes=nodes, mids=mids)))
        if ((probe.width, probe.height) != (skin.width, skin.height)
                or [e.straight for e in probe.edges] != [e.straight for e in skin.edges]):
            raise ValueError('Subdivision changed, remeasure this candidate')
        p, n = probe.grid()
        outer = boundary(probe.machine(p+side*probe.h*n), index)
        return outer @ normal - plane[3]

    initial = evaluate(np.zeros(3))
    # Explicit differences avoid finite steps below Unity's float precision.
    step = max(limit*.002, 8*np.finfo('f').eps*np.max(np.abs(controls)))
    if step > limit*.1:
        raise ValueError('Insufficient precision at this scale')

    def residual(x):
        gap = evaluate(x) + margin
        return np.r_[gap, 2*np.maximum(gap, 0), .05*x] / limit

    def jac(x):
        return np.column_stack([(residual(x+d)-residual(x-d))/(2*step)
                                for d in np.eye(3)*step])

    result = least_squares(residual, np.zeros(3), jac=jac, bounds=(-limit, limit),
                           max_nfev=48)
    after = evaluate(result.x)
    return dict(offsets=result.x, controls=controls+result.x[:, None]*normal,
                before=initial, after=after, converged=bool(result.success),
                peak_gap=max(0., float(after.max())), overlap=max(0., float(-after.min())))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('records', type=Path)
    cli.add_argument('panel')
    cli.add_argument('edge', type=int)
    cli.add_argument('side', type=int)
    cli.add_argument('out', type=Path)
    cli.add_argument('--plane', type=float, nargs=4, required=True)
    cli.add_argument('--margin', type=float, default=0.)
    a = cli.parse_args()
    if a.out.exists():
        cli.error('Use a fresh path')
    report = suggest(load(a.records)['records'][a.panel], a.edge, a.side, a.plane, a.margin)
    dump(a.out, report)
    print(report['offsets'], report['peak_gap'], report['overlap'])
