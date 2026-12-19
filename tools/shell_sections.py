# Besiege LowPoly | Copyright (c) 2026 xsd
"""Local source sections and a linearized correction for joined thick skins.

Coordinates, normals and lengths must be in a single common frame. Section
probes are registered by the modeller, independently of the skin topology.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from hybridfit.ray import engine
from rail_fit import length, unit
from profile_evidence import first_hit


def radial(mesh, center, direction, axis, angles, radii, outside, minimum):
    """First radial crossing. Caller isolates the exterior without wheels or internals."""
    center, direction, axis, angles, radii = map(
        lambda x: np.asarray(x, float), (center, direction, axis, angles, radii))
    if (any(v.shape != (3,) for v in (center,direction,axis))
            or angles.ndim != 1 or not len(angles) or radii.ndim != 1 or len(radii)<2
            or not np.all(np.diff(radii)>0) or radii[0]<0 or outside<=minimum
            or not np.isfinite(np.r_[center,direction,axis,angles,radii,outside,minimum]).all()
            or length(axis)<1e-9 or length(np.cross(axis,direction))<1e-9):
        raise ValueError("Invalid section frame or sampling interval")
    axis = unit(axis)
    y = unit(np.cross(axis,direction))
    x = unit(np.cross(y,axis))
    rays = np.cos(angles[:,None])*x + np.sin(angles[:,None])*y
    origins = center + outside*axis + rays[:,None]*radii[None,:,None]
    p = origins.reshape(-1,3)
    d,_ = first_hit(mesh,engine(mesh),p,np.tile(-axis,(len(p),1)),origins.shape[:2])
    depth = outside-d
    ok = depth>=minimum
    idx = np.argmax(ok,axis=1)
    visible = ok.any(1) & (idx>0)
    radius = np.full(len(angles),np.nan)
    radius[visible] = (radii[idx[visible]]+radii[idx[visible]-1])*.5
    return radius, depth, idx, rays


def sheet(surface, direction):
    """Select the requested exterior sheet and build Coons displacement weights."""
    if not surface.quad or np.shape(direction)!=(3,) or not np.isfinite(direction).all():
        raise ValueError("Expected a quadrilateral and a finite direction")
    p,n = surface.grid()
    mesh = np.stack([surface.machine(p+sign*n*surface.h) for sign in [1,-1]]).astype(float)
    delta = mesh[0]-mesh[1]
    sign = np.mean(delta,axis=(0,1)) @ direction
    if abs(sign)<1e-10:
        raise ValueError("Ambiguous sheet side")
    g = mesh[int(sign<0)]
    v,u = np.meshgrid(np.linspace(0,1,len(p)),np.linspace(0,1,p.shape[1]),indexing='ij')
    weights = np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v,
                        4*u*(1-u)*(1-v),4*u*v*(1-v),4*u*(1-u)*v,4*(1-u)*v*(1-v)],-1)
    for j,e in enumerate(surface.edges):
        if e.straight:
            weights[:,:,4+j] = 0.
    return g, weights


def interpolate(a,t):
    q = np.clip(t,0,1)*(len(a)-1)
    i = np.minimum(q.astype(int),len(a)-2)
    return a[i]+(q-i)[:,None]*(a[i+1]-a[i])


def border(data, edge, t):
    p,w = (np.rot90(x,edge) for x in data)
    a,b = [interpolate(row,t) for row in p[:2]]
    u,v = [interpolate(row,t) for row in w[:2]]
    tangent = unit(interpolate(p[0],t+.001)-interpolate(p[0],t-.001))
    outward = unit(a-b-tangent*((a-b)*tangent).sum(1,keepdims=True))
    return a,u,b,v,outward


class SectionFit:
    """Linearize at each iteration. Rebuild the game mesh after every step."""
    def __init__(self, surfaces, directions, fixed=()):
        self.names = sorted(set(directions)-set(fixed))
        self.at = {k:24*i for i,k in enumerate(self.names)}
        self.data = {k:sheet(surfaces[k],np.asarray(d,float)) for k,d in directions.items()}
        self.rows, self.cols, self.vals, self.targets = [],[],[],[]

    def equation(self, terms, axis, goal, weight):
        n = np.atleast_2d(axis)
        values = np.broadcast_to(weight,len(n))
        base = len(self.targets)
        self.targets.extend(np.broadcast_to(goal,len(n))*values)
        for key,coeff in terms:
            if key not in self.at:
                continue
            matrix = (np.asarray(coeff)[:,:,None]*n[:,None,:]*values[:,None,None]).reshape(len(n),24)
            i,j = np.nonzero(matrix)
            self.rows.append(i+base)
            self.cols.append(j+self.at[key])
            self.vals.append(matrix[i,j])

    def reference(self, mesh, directions, reach, strength=1.):
        """Point-to-plane residuals from first hits on the isolated source surface."""
        if not 0 < reach < np.inf or not 0 <= strength < np.inf:
            raise ValueError("Invalid reference reach or weight")
        tree = engine(mesh)
        for k in self.names:
            pos,w = self.data[k]
            p = pos.reshape(-1,3)
            n = unit(np.cross(*np.gradient(pos,axis=(0,1)))).reshape(-1,3)
            n *= np.where(n@directions[k]<0,-1,1)[:,None]
            n = unit(n+unit(np.array(directions[k]))*.45)
            d,f = first_hit(mesh,tree,p+n*reach,-n,(len(p),))
            normals = mesh.face_normals[f]
            dot = (normals*n).sum(1)
            ids = (f>=0)&(abs(d-reach)<.74*reach)&(abs(dot)>.52)
            self.equation([(k,w.reshape(-1,8)[ids])],normals[ids],
                          ((reach-d)*dot)[ids],strength)

    def join(self, k, e, l, f, direction, overlap, smooth, intervals=((0,1),(1,0)),
             weight=1.):
        """Fit height and slope separately. smooth=0 preserves design creases."""
        if (k==l or e not in range(4) or f not in range(4)
                or np.shape(intervals)!=(2,2) or np.shape(direction)!=(3,)
                or not np.isfinite(direction).all() or length(np.asarray(direction)) < 1e-9
                or not 0 < overlap < np.inf or not 0 <= smooth < np.inf
                or not 0 < weight < np.inf
                or any(not (0<=a<=1 and 0<=b<=1 and a!=b) for a,b in intervals)):
            raise ValueError("Invalid join")
        t,v = [np.linspace(a,b,13) for a,b in intervals]
        a,u,aa,uu,x = border(self.data[k],e,t)
        b,w,bb,ww,y = border(self.data[l],f,v)
        side = unit(x-y)
        tangent = unit(np.gradient(a+b,axis=0))
        n = unit(np.cross(tangent,side))
        n *= np.where(n@direction<0,-1,1)[:,None]
        terms = [(k,u),(l,-w)]
        self.equation(terms,n,((b-a)*n).sum(1),3.*weight)
        offset = ((a-b)*side).sum(1)
        self.equation(terms,side,overlap-offset,weight*np.where(offset<overlap,1.75,.56))
        if smooth:
            ha = np.maximum(abs(((a-aa)*side).sum(1)),overlap*2)
            hb = np.maximum(abs(((b-bb)*side).sum(1)),overlap*2)
            scale = np.minimum(ha,hb)
            ca,cb = scale/ha,scale/hb
            rise = ((aa-a)*ca[:,None]+(bb-b)*cb[:,None])
            self.equation([(k,(uu-u)*ca[:,None]),(l,(ww-w)*cb[:,None])],
                          n,-(rise*n).sum(1),smooth*weight)

    def solve(self, limit, damp=1.):
        if not 0 < limit < np.inf or not 0 < damp < np.inf:
            raise ValueError("Expected positive regularization and step bound")
        if not self.names or not self.vals:
            return {}
        a = coo_matrix((np.concatenate(self.vals),(np.concatenate(self.rows),
                       np.concatenate(self.cols))),shape=(len(self.targets),len(self.names)*24)).tocsr()
        d = lsmr(a,self.targets,damp=damp,atol=1.e-8,btol=1.e-8)[0].reshape(-1,8,3)
        d[:,4:] += .5*(d[:,:4]+np.roll(d[:,:4],-1,axis=1))
        scale = np.minimum(1.,limit/np.maximum(length(d).max(1),1e-12))
        return {name:move*factor for name,move,factor in zip(self.names,d,scale)}
