# Besiege LowPoly | Copyright (c) 2026 xsd
"""Estimate shared displacements from fresh silhouette observations in source units.
No accepted cameras or fixture-specific coordinates are used for fitting.
"""
from dataclasses import replace
import numpy as np
import trimesh as tr
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from optics import project
from autoview import frame, sphere
from hybridfit.codec import checked, sample
from hybridfit.ray import engine
from profile_evidence import first_hit
from flowlines import orientation


def edges(mask):
    """Subpixel transitions, interior sample IDs, and outward screen normals."""
    gx,gy=np.gradient(-gaussian_filter(mask.astype(float),1.35))
    pts=[];ids=[];dirs=[]
    for ax in range(2):
        i,j=np.nonzero(np.diff(mask,axis=ax))
        p=np.column_stack((i,j))
        delta=np.eye(2,dtype=int)[ax]
        u,v=(p+delta).T
        inside=p+(~mask[i,j])[:,None]*delta
        ids.append(inside[:,0]*mask.shape[1]+inside[:,1])
        pts.append(p+.5*delta)
        dirs.append(np.column_stack((gx[i,j]+gx[u,v],gy[i,j]+gy[u,v])))
    n=np.vstack(dirs)
    return np.vstack(pts),np.concatenate(ids),n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-9)


def observe(source, geo, editable, seed, pixels=480, views=38, reach=.012):
    if pixels<100 or views<6 or not 0<reach<.1 or not set(editable)<=set(geo):
        raise ValueError('Invalid sampling range or part list')
    mesh=tr.util.concatenate(list(geo.values()))
    active=np.repeat([k in editable for k in geo],[len(m.faces) for m in geo.values()])
    trees=engine(source),engine(mesh)
    axes,_=frame(source.triangles)
    bound=np.stack([np.minimum(source.bounds[0],mesh.bounds[0]),np.maximum(source.bounds[1],mesh.bounds[1])])
    observations=[]
    for e in np.vstack([axes,-axes,sphere(views,seed)@axes]):
        o,d,shape=project(bound,e,pixels,source.scale*2)
        a,_=first_hit(source,trees[0],o,d,(len(o),))
        b,j=first_hit(mesh,trees[1],o,d,(len(o),))
        ref,ia,na=edges(np.isfinite(a).reshape(shape))
        now,ib,nb=edges(np.isfinite(b).reshape(shape))
        if not len(ref) or not len(now):continue
        plane=np.stack([o[shape[1]]-o[0],o[1]-o[0]])
        step=np.linalg.norm(plane[0])
        dist,k=cKDTree(ref).query(now)
        cosine=(na[k]*nb).sum(1)
        # Avoid fitting across an unrelated foreground occluder or an opposing rim.
        ok=(dist*step<source.scale*reach)&(cosine>.55)&active[j[ib]]
        ok&=abs(a[ia[k]]-b[ib])<.09*source.scale
        idx=ib[ok]
        pt=o[idx]+d[idx]*b[idx,None]
        n=nb[ok]@plane/step
        diff=((ref[k[ok]]-now[ok])*nb[ok]).sum(1)*step
        w=cosine[ok]**2/(1+(dist[ok]*step/(reach*source.scale*.45))**2)
        observations.append(np.column_stack((pt,n,diff,w)))
    if not observations or not sum(map(len,observations)):
        raise ValueError('No paired contours on editable assembly')
    return np.vstack(observations)


def stencil(x, origin, cell):
    q=(np.asarray(x)-origin)/cell
    base=np.floor(q).astype(int)
    z=q-base
    bits=np.indices((2,2,2)).reshape(3,-1).T
    return base[:,None,:]+bits,np.where(bits,z[:,None,:],1-z[:,None,:]).prod(2)


def solve(obs, origin, cell, damping=4., smooth=1.2):
    """Trilinear displacement field with a first-difference prior on neighbouring cells."""
    if not np.isfinite([cell,damping,smooth]).all() or min(cell,damping)<=0 or smooth<0:
        raise ValueError('Invalid regularization')
    xyz,w=stencil(obs[:,:3],origin,cell)
    coords,ix=np.unique(xyz.reshape(-1,3),axis=0,return_inverse=True)
    lookup={tuple(x):i for i,x in enumerate(coords)}
    n=3*len(coords)
    weights=np.sqrt(obs[:,7])
    a=(weights[:,None,None]*w[:,:,None]*obs[:,None,3:6]).ravel()
    cols=(ix.reshape(-1,1)*3+np.arange(3)).ravel()
    mat=coo_matrix((a,(np.repeat(np.arange(len(obs)),24),cols)),shape=(len(obs),n)).tocsr()
    pairs=cKDTree(coords).query_pairs(1.01,output_type='ndarray')
    reg=coo_matrix((np.tile([1.,-1.],3*len(pairs)),
        (np.repeat(np.arange(3*len(pairs)),2),(pairs[:,None,:]*3+np.arange(3)[None,:,None]).ravel())),
        shape=(3*len(pairs),n)).tocsr()
    system=mat.T@mat+damping*eye(n)+smooth*(reg.T@reg)
    step=spsolve(system,mat.T@(weights*obs[:,6])).reshape(-1,3)
    def field(points):
        corners,m=stencil(points,origin,cell)
        vec=np.array([step[lookup[tuple(x)]] if tuple(x) in lookup else np.zeros(3)
                      for x in corners.reshape(-1,3)]).reshape(len(points),8,3)
        return np.sum(vec*m[:,:,None],axis=1)
    return field


def move(specs,editable,field,scale,limit,gain=1.):
    """Move an explicitly selected group together. Preserve straight edges and rigid details."""
    if (not editable or not set(editable)<=set(specs) or min(scale,limit,gain)<=0
            or not np.isfinite([scale,limit,gain]).all()):
        raise ValueError('Invalid edit group, limit or scale')
    out=dict(specs)
    for k,mode in editable.items():
        a=specs[k]
        pts=np.vstack([a.nodes,a.mids])
        delta=field(pts/scale)*gain
        delta*=np.minimum(1.,limit/np.maximum(np.linalg.norm(delta,axis=1),1.e-12))[:,None]
        if mode=='rigid':
            delta[:]=delta.mean(0)
        elif mode=='skin' and len(a.nodes)==4:
            for i,e in enumerate(checked(a).edges):
                if e.straight:delta[i+4]=.5*(delta[i]+delta[(i+1)%4])
        else:
            raise ValueError('Unsupported field mode or shape')
        p=pts+scale*delta
        sp=replace(a,nodes=p[:len(a.nodes)],mids=p[len(a.nodes):])
        u=checked(sp)
        m=sample(sp,scale)
        if m.volume<0:m.invert()
        if not m.is_volume or orientation(m,[u.width,u.height]):
            raise ValueError('Invalid deformed grid '+k)
        out[k]=sp
    return out


def per_view(candidate, references):
    """No mean compensation. Require aligned snapshots, including the source digest in camera ID."""
    if not references or not candidate.get('cameras'):
        raise ValueError('Reference and camera identity required')
    data=[]
    for record in [candidate,*references]:
        arr=np.asarray(record['views'],float)
        if (record.get('cameras')!=candidate['cameras'] or arr.ndim!=2 or not len(arr)
                or not arr.shape[1] or not np.isfinite(arr).all()
                or (data and data[0].shape!=arr.shape) or np.any((arr[:,0]<0)|(arr[:,0]>1))):
            raise ValueError('Mismatched camera/source or invalid measurements')
        data.append(arr)
    ref=np.maximum.reduce([a[:,0] for a in data[1:]])
    gains=data[0][:,0]-ref
    return dict(count=len(gains),worst=float(np.min(gains)),regressed=np.flatnonzero(gains<0).tolist(),
                deltas=gains.tolist(),mean=float(data[0][:,0].mean()))
