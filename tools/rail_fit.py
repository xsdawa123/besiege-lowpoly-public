# Besiege LowPoly | Copyright (c) 2026 xsd
"""Suggest local edge extensions between paired quadrilateral skins in machine space.
Use original/readback measurements to select joins. No automatic edits to saves.
"""
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from hybridfit.surface import Surface


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(length(a)[..., None], 1e-12)


def outline(surface, edge):
    """Two actual rails and the adjacent band. Order follows the control ring."""
    p, n = surface.grid()
    bands = np.stack([surface.machine(p + sign * n * surface.h) for sign in (1,-1)])
    a = np.rot90(bands, edge, (1,2)).astype(float)
    return a[:,0], a[:,1]


def sample_line(line, t):
    u = np.clip(t, 0., 1.) * (len(line)-1)
    i = np.minimum(u.astype(int), len(line)-2)
    return line[i] + (u-i)[..., None]*(line[i+1]-line[i])


def matches(surfaces, allowed, max_gap):
    """Suggest nearby complete edges. Partial joins must be registered separately."""
    if not np.isfinite(max_gap) or max_gap<=0:
        raise ValueError("Need a positive search radius")
    keys = [(name,j) for name,s in surfaces.items() if name in allowed and s.quad
            for j in range(4)]
    if not keys:
        return
    ends = np.array([[surfaces[n].edges[j](f) for f in (0.,1.)] for n,j in keys],float)
    span = length(ends[:,0]-ends[:,1])
    centers = ends.mean(axis=1)
    t = np.linspace(0,1,9)
    for i,j in sorted(cKDTree(centers).query_pairs(max_gap)):
        k,e = keys[i]
        l,f = keys[j]
        if k==l:
            continue
        err, order = min((length(ends[i]-ends[j,::s]).max(),s) for s in (1,-1))
        limit = min(max_gap, .36*min(span[i],span[j]))
        if err>limit:
            continue
        u = surfaces[k].edges[e](t)
        v = surfaces[l].edges[f](t[::order])
        if length(u-v).max()<=limit:
            yield k,e,l,f,order


def rim_frame(surface, edge, t):
    rim,band = outline(surface,edge)
    inner = sample_line(band.mean(0),t)
    outer = sample_line(rim.mean(0),t)
    tangent = unit(sample_line(rim.mean(0),t+.001)-sample_line(rim.mean(0),t-.001))
    side = outer-inner
    out = unit(side - tangent * (side*tangent).sum(-1)[:,None])
    offset = sample_line((rim[0]-rim[1])*.5,t)
    return outer, out, offset


def edge_moves(surfaces, pairs, fraction=.16, maximum=.04):
    """Compute simultaneous overlap on both sides without moving unrelated rims.

    Size the overlap against the two local half-thicknesses. Preserve a straight
    edge as a line. Reject back-to-back covers and parallel stacked details.
    """
    if not 0<fraction<=1 or not np.isfinite(maximum) or maximum<=0:
        raise ValueError("Invalid extension")
    t=np.array([.02,.5,.98])
    changes={}
    for k,e,l,f,order in pairs:
        if k==l or order not in (-1,1) or e not in range(4) or f not in range(4):
            raise ValueError("Invalid pair")
        a,u,r = rim_frame(surfaces[k],e,t)
        b,v,s = rim_frame(surfaces[l],f,t[::order])
        if np.median((u*v).sum(1))>-.18:
            continue
        cross=unit(u-v)
        gap=((b-a)*cross).sum(1)
        thickness=np.minimum(length(r),length(s))
        goal=np.minimum(thickness*fraction,maximum)
        step=np.minimum(np.maximum(goal+.5*gap,0),maximum)
        for key,edge,direction,sign in [(k,e,u,1),(l,f,v,order)]:
            movement=(direction*step[:,None])[::sign]
            old=changes.setdefault(key,{}).get(edge)
            if old is None or length(old).mean()<length(movement).mean():
                changes[key][edge]=movement
    return changes


def deform(spec, moves, factor=1.):
    """Apply local offsets together. Keep adjacent corner contributions on midpoints."""
    if len(spec.nodes)!=4 or spec.mask or not 0<=factor<=1:
        raise ValueError("Expected an ordered quad and a bounded step")
    corners=np.zeros((4,3))
    bow=np.zeros_like(corners)
    original=Surface(spec)
    for j,d in moves.items():
        if j not in range(4) or np.shape(d)!=(3,3) or not np.isfinite(d).all():
            raise ValueError("Invalid edge controls")
        corners[j]+=d[0]
        corners[(j+1)%4]+=d[2]
        if not original.edges[j].straight:
            bow[j]=d[1]-.5*(d[0]+d[2])
    mids=bow+.5*(corners+np.roll(corners,-1,axis=0))
    return replace(spec,nodes=np.asarray(spec.nodes)+factor*corners,
                   mids=np.asarray(spec.mids)+factor*mids)


def facing(surfaces, pairs, mesh):
    """Choose an exposed side of each pair from the first intersection on both flanks."""
    from hybridfit.ray import engine
    t = np.linspace(.09,.91,7)
    origins, rays, radius = [], [], []
    for k,e,l,f,order in pairs:
        a,u,r = rim_frame(surfaces[k],e,t)
        b,v,s = rim_frame(surfaces[l],f,t[::order])
        n = unit(np.cross(np.gradient(a+b,axis=0),u-v))
        width = np.maximum(length(r),length(s))
        p = np.stack([a-u*width[:,None]*1.25,b-v*width[:,None]*1.25])
        origins.append(p)
        rays.append(np.stack([n,n]))
        radius.append(width)
    if not pairs:
        return []
    tree=engine(mesh)
    p=np.array(origins).reshape(-1,3)
    n=np.array(rays).reshape(-1,3)
    view=mesh.scale*1.5
    scores=[]
    for sign in (1,-1):
        q,ids,_=tree.intersects_location(p+sign*view*n,-sign*n,multiple_hits=False)
        d=np.full(len(p),np.inf)
        d[ids]=length(q-p[ids])
        z=d.reshape(len(pairs),2,len(t))/np.maximum(np.array(radius)[:,None],1.e-9)
        scores.append((z.max(1)<2.8).sum(1))
    return [0 if max(a,b)<2 else 1 if a>=b else -1 for a,b in zip(*scores)]


def align(surfaces, pairs, signs, maximum, fraction=.18, fixed=()):
    """Joint linearized fit of opposing thick edges. All distances are in mesh units.

    Control variables are corner translations and extra bow at a curved midpoint.
    The signed separation is measured in the cross section normal to each rail.
    Never change tangents by welding an entire panel or by moving a locked part.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsmr
    if len(signs)!=len(pairs) or not (0<maximum<np.inf and 0<fraction<=1):
        raise ValueError("Invalid fit settings")
    keys={name for k,_,l,_,_ in pairs for name in (k,l)}-set(fixed)
    if not keys:
        return {}
    start={k:i*24 for i,k in enumerate(sorted(keys))}
    ri,ci,values,target=[],[],[],[]
    def weights(key,edge,x):
        if key not in start:
            return {}
        c=start[key]
        d={c+edge*3:1-x,c+((edge+1)%4)*3:x}
        if not surfaces[key].edges[edge].straight:
            d[c+(4+edge)*3]=4*x*(1-x)
        return d
    def equation(q,n,goal,w):
        for col,f in q.items():
            for i,value in enumerate(n):
                ri.append(len(target))
                ci.append(col+i)
                values.append(value*f*w)
        target.append(goal*w)
    t=np.linspace(.025,.975,11)
    for (k,e,l,f,order),sign in zip(pairs,signs):
        if sign==0:
            continue
        if sign not in (-1,1) or order not in (-1,1) or k==l:
            raise ValueError("Expected two different edges with a facing direction")
        a,u,r=rim_frame(surfaces[k],e,t)
        b,v,s=rim_frame(surfaces[l],f,t[::order])
        cross=unit(u-v)
        n=sign*unit(np.cross(np.gradient(a+b,axis=0),cross))
        cross=unit(cross-n*(n*cross).sum(1)[:,None])
        diff=a+r*np.sign((r*n).sum(1))[:,None]-b-s*np.sign((s*n).sum(1))[:,None]
        extent=np.minimum(length(r),length(s))
        for i,x in enumerate(t):
            if (u[i]@v[i])>.45 or length(n[i])<.9:
                continue
            q=weights(k,e,x)
            q.update({col:-w for col,w in weights(l,f,x if order==1 else 1-x).items()})
            gap=diff[i]@cross[i]
            lift=diff[i]@n[i]
            # Penalize exposed height steps. Preserve existing deep overlaps.
            goal=np.clip(extent[i]*fraction-gap,0,maximum*1.8)
            equation(q,cross[i],goal,1.1 if gap<=0 else .7)
            equation(q,n[i],np.clip(-lift,-maximum,maximum),1.55)
    if not target:
        return {}
    a=coo_matrix((values,(ri,ci)),shape=(len(target),len(start)*24)).tocsr()
    solution=lsmr(a,target,damp=.55,atol=1.e-8,btol=1.e-8)[0]
    moves={}
    for key,c in start.items():
        d=solution[c:c+24].reshape(8,3)
        if length(d).max()<1.e-9:
            continue
        # Split each shared corner displacement between both incident controls.
        d*=min(1., maximum/max(length(d[:4]).max(),length(d[4:]+.5*(
            d[:4]+np.roll(d[:4],-1,axis=0))).max()))
        moves[key]={}
        for j in range(4):
            x,y=d[j]*.5,d[(j+1)%4]*.5
            moves[key][j]=np.stack([x,d[4+j]+.5*(x+y),y])
    return moves
