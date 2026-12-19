# Besiege LowPoly | Copyright (c) 2026 xsd
"""Compare visible diffuse isophotes on aligned meshes without smoothing across panels."""
import numpy as np
import trimesh as tr
from .ray import engine


def _unit(v):
    v=np.asarray(v,dtype=float)
    if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1.e-10:
        raise ValueError('expected a nonzero finite 3-vector')
    return v/np.linalg.norm(v)


def _field(mesh,origin,direction):
    flat=origin.reshape(-1,3)
    f,k,p=engine(mesh).intersects_id(flat,np.tile(direction,(len(flat),1)),
                                     multiple_hits=False,return_locations=True)
    result=np.full((len(flat),4),np.nan)
    if len(k):
        w=tr.triangles.points_to_barycentric(mesh.triangles[f],p)
        n=(mesh.vertex_normals[mesh.faces[f]]*w[:,:,None]).sum(1)
        length=np.linalg.norm(n,axis=1)
        valid=length>1.e-10
        result[k[valid],:3]=n[valid]/length[valid,None]
        result[k[valid],3]=(p[valid]-flat[k[valid]])@direction
    return result.reshape(*origin.shape[:-1],4)


def _crossings(field,light,threshold,step,max_jump):
    v=field[:,:,:3]@light-threshold
    left,right=v[:,:-1],v[:,1:]
    dz=np.abs(np.diff(field[:,:,3],axis=1))
    hit=(left>0)&(right<=0)&(dz<=max_jump)
    count=hit.sum(1)
    pos=np.full(len(v),np.nan)
    i=np.flatnonzero(count==1)
    j=hit[i].argmax(1)
    pos[i]=step*(j+left[i,j]/(left[i,j]-right[i,j]))
    return pos,count


def compare(reference,candidate,*,center,eye,scan,width,height,lights,
            columns=101,samples=201,threshold=.1,max_jump):
    """Scan each column from bright to dark. Directions and sizes use model space.

    eye points toward the viewer, scan along the column. center is the window
    midpoint. max_jump limits adjacent ray depth change, in model units.
    Use one window per expected transition. Keep exported vertex normals.
    """
    center=np.asarray(center,dtype=float)
    n,d=_unit(eye),_unit(scan)
    if abs(n@d)>1.e-6 or center.shape!=(3,) or not np.isfinite(center).all():
        raise ValueError('finite center and perpendicular eye/scan required')
    if (min(columns,samples)<2 or not np.isfinite([width,height,max_jump,threshold]).all()
            or min(width,height,max_jump)<=0 or not 0<=threshold<1):
        raise ValueError('invalid sampling window or threshold')
    directions=[_unit(x) for x in lights]
    if not directions:raise ValueError('no lights')
    lateral=np.linspace(-width/2,width/2,columns)
    along=np.linspace(-height/2,height/2,samples)
    offset=max(np.max((m.bounding_box.vertices-center)@n) for m in (reference,candidate))
    o=center+n*(offset+max(width,height))+lateral[:,None,None]*np.cross(n,d)+along[None,:,None]*d
    a,b=(_field(m,o,-n) for m in (reference,candidate))
    va,vb=np.isfinite(a[:,:,3]),np.isfinite(b[:,:,3])
    stats=dict(rays=int(va.size),reference_hits=int(va.sum()),candidate_hits=int(vb.sum()),
               missing_hits=int((va&~vb).sum()),extra_hits=int((vb&~va).sum()),lights=[])
    for light in directions:
        x,c=_crossings(a,light,threshold,along[1]-along[0],max_jump)
        y,k=_crossings(b,light,threshold,along[1]-along[0],max_jump)
        valid=np.isfinite(x)&np.isfinite(y)
        diff=np.abs(x[valid]-y[valid])
        error=None
        if len(diff):
            worst=int(np.flatnonzero(valid)[diff.argmax()])
            error=dict(mean=float(diff.mean()),p95=float(np.percentile(diff,95)),
                       peak=float(diff.max()),worst_column=worst,
                       lateral=float(lateral[worst]),signed_shift=float(y[worst]-x[worst]))
        stats['lights'].append(dict(light=light.tolist(),columns=int(columns),paired=int(valid.sum()),
            reference_none=int((c==0).sum()),reference_multiple=int((c>1).sum()),
            candidate_none=int((k==0).sum()),candidate_multiple=int((k>1).sum()),
            missing=np.flatnonzero((c==1)&(k==0)).tolist(),
            extra=np.flatnonzero(k>c).tolist(),error=error))
    return stats
