# Besiege LowPoly | Copyright (c) 2026 xsd
"""Fit contact against the sampled, thickened partner surface at final scale."""
from dataclasses import replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr

from rail_fit import Surface, outline, sample_line, rim_frame, unit, length


def resized(spec, ratio, margin=.00025):
    """Scale about the origin. Clamp curved-edge sag above the engine cutoff.

    The resulting mesh must be checked at its new tessellation before use.
    """
    if not 0 < ratio < np.inf or not 0 < margin < .01:
        raise ValueError("Invalid scale or curve margin")
    nodes = np.asarray(spec.nodes) * ratio
    mids = np.asarray(spec.mids) * ratio
    chord = (nodes + np.roll(nodes, -1, axis=0)) / 2
    for i, edge in enumerate(Surface(spec).edges):
        delta = mids[i] - chord[i]
        if edge.straight:
            if length(delta) >= .01:
                mids[i] = chord[i] + unit(delta) * (.01 - margin)
        elif length(delta) < .01 + margin:
            mids[i] = chord[i] + unit(delta) * (.01 + margin)
    return replace(spec, nodes=nodes, mids=mids, pos=np.asarray(spec.pos)*ratio,
                   scale=np.asarray(spec.scale)*ratio)


def contact_moves(surfaces, pairs, signs, limit, overlap=.25, fixed=(), partial=()):
    """Solve opposing rim heights on actual segments with shared corner controls.

    partial entries are (name, edge, t, other, edge, t, outward_unit_normal).
    These are explicit source-confirmed correspondences, not proximity matches.
    """
    if not 0 < limit < np.inf or not 0 < overlap <= 1 or len(pairs) != len(signs):
        raise ValueError("Invalid fit parameters")
    keys = sorted(({p[i] for p in pairs for i in (0, 2)} |
                   {p[i] for p in partial for i in (0, 3)}) - set(fixed))
    col = {k: i*24 for i,k in enumerate(keys)}
    rows, cols, vals, right = [], [], [], []
    cache = {}

    def rail(k, e, t, normal):
        if e not in range(4) or not 0 <= t <= 1 or not surfaces[k].quad:
            raise ValueError("Expected a point on a quadrilateral edge")
        if (k, e) not in cache:
            cache[k, e] = outline(surfaces[k], e)
        rim, band = cache[k, e]
        p = np.array([sample_line(line, np.array(t)) for line in rim])
        side = int((p[1]-p[0]) @ normal > 0)
        a = p[side]
        b = sample_line(band[side], np.array(t))
        count = len(rim[side])-1
        j = min(int(t*count), count-1)
        tangent = unit(rim[side, j+1] - rim[side, j])
        outward = unit((a-b) - ((a-b) @ tangent)*tangent)
        n = unit(np.cross(tangent, outward))
        n *= np.sign(n @ normal)
        weights = {}
        if k in col:
            start = col[k]
            weights[start + e*3] = 1-t
            weights[start + ((e+1)%4)*3] = t
            if not surfaces[k].edges[e].straight:
                x, y = j/count, (j+1)/count
                weights[start + 12 + 3*e] = 4*((1-(t*count-j))*x*(1-x)+(t*count-j)*y*(1-y))
        return a, outward, n, length(p[1]-p[0])*.5, weights

    def constrain(k, e, t, other, f, v, normal, priority):
        n = np.asarray(normal, float)
        if k == other or n.shape != (3,) or not np.isfinite(n).all() or length(n) < 1e-6:
            raise ValueError("Invalid contact")
        n = unit(n)
        a, u, na, ha, wa = rail(k, e, t, n)
        b, w, nb, hb, wb = rail(other, f, v, n)
        if min(na@n, nb@n) < .33 or u@w > .45:
            return
        cross = unit(u-w)
        d = a-b
        h = min(ha,hb)
        weights = {**wa, **{i:-x for i,x in wb.items()}}

        def emit(axis, error, weight):
            for c, scale in weights.items():
                for axis_id in range(3):
                    rows.append(len(right))
                    cols.append(c+axis_id)
                    vals.append(axis[axis_id]*scale*weight*priority)
            right.append(np.clip(error,-limit*1.75,limit*1.75)*weight*priority)

        # Bound overlap. Deep overhangs can create repeated ownership reversals.
        desired = h*overlap
        emit(cross, np.clip(d@cross, desired, 2.2*desired) - d@cross, 1.35)
        # Test each lip against the other sheet's own tangent, in both directions.
        emit(nb, -(d@nb), 1.65 if d@nb > 0 else .46)
        emit(na, -(d@na), 1.65 if d@na < 0 else .46)

    ts = np.linspace(.015,.985,13)
    for (k,e,l,f,order),sign in zip(pairs,signs):
        if not sign:
            continue
        if order not in (-1,1) or sign not in (-1,1):
            raise ValueError("Invalid edge order or facing")
        a,u,_ = rim_frame(surfaces[k],e,ts)
        b,v,_ = rim_frame(surfaces[l],f,ts[::order])
        normals = sign*unit(np.cross(np.gradient(a+b,axis=0),u-v))
        for t,q,n in zip(ts,ts[::order],normals):
            if length(n) > .9:
                constrain(k,e,t,l,f,q,n,1.)
    for item in partial:
        constrain(*item,3.)
    if not right or not keys:
        return {}
    matrix = coo_matrix((vals,(rows,cols)),shape=(len(right),24*len(keys))).tocsr()
    solution = lsmr(matrix,right,damp=.92,atol=1e-8,btol=1e-8)[0]
    moves = {}
    for k, start in col.items():
        controls = solution[start:start+24].reshape(8,3)
        a = controls[:4]
        b = np.roll(a,-1,axis=0)
        peak = max(length(a).max(),length(controls[4:]+(a+b)*.5).max())
        if peak > 1e-10:
            scale = min(1.,limit/peak)
            moves[k] = {j: scale*np.stack([a[j]/2, controls[4+j]+(a[j]+b[j])/4, b[j]/2])
                        for j in range(4)}
    return moves

def tip_move(edge, fraction, tip, partner, normal, overlap, setback, maximum):
    """Taper an end correction toward the next corner.

    A T-junction near a short rail end often needs more length along that
    rail. Spreading both sides across its width would miss the contact.
    All points, directions and lengths must use the same machine frame.
    """
    a, b, n = np.asarray([tip, partner, normal], float)
    if (edge not in range(4) or not 0 <= fraction <= 1 or n.shape != (3,) or
            not np.isfinite([a,b,n]).all() or length(n) < 1e-9 or
            not 0 < maximum < np.inf or not 0 <= overlap <= maximum or
            not 0 <= setback <= maximum):
        raise ValueError("Invalid terminal contact")
    n = unit(n)
    delta = b-a
    lateral = delta - (delta@n)*n
    if length(lateral) < 1.e-9:
        raise ValueError("No tangent direction across contact")
    d = lateral + unit(lateral)*overlap + n*((delta@n)-setback)
    d *= min(1., maximum/length(d))
    if fraction >= 2/3:
        return (edge+1)%4, np.outer([1.,.75,.5], d)
    if fraction <= 1/3:
        return (edge-1)%4, np.outer([.5,.75,1.], d)
    raise ValueError("Interior contact needs a rail fit")
