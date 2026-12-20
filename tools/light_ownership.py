# Besiege LowPoly | Copyright (c) 2026 xsd
"""Trace highlight boundaries to exposed skins and their side walls, including ambiguous source rows."""
from collections import Counter
import numpy as np
import trimesh as tr
from hybridfit.ray import engine
from paired_views import rim_edges
from shading import boundary_samples, unit


def rays(w):
    eye,scan=unit(np.array(w['eye'],float)),unit(np.array(w['scan'],float))
    x=np.linspace(-.5,.5,w.get('samples',201))*w['height']
    y=np.linspace(-.5,.5,w.get('columns',101))*w['width']
    p=np.array(w['center'])+y[:,None,None]*np.cross(eye,scan)+x[None,:,None]*scan
    return p,eye


def sample_field(mesh,tree,xyz,eye,normals,labels):
    p=xyz.reshape(-1,3)
    size=mesh.scale+np.linalg.norm(mesh.bounds.mean(0)-p.mean(0))
    origin=p+eye*size
    hit,ids,faces=tree.intersects_location(origin,np.broadcast_to(-eye,p.shape).copy(),multiple_hits=False)
    who=np.full(len(p),-1,int)
    field=np.full((len(p),4),np.nan)
    if len(ids):
        weights=tr.triangles.points_to_barycentric(mesh.triangles[faces],hit)
        field[ids,:3]=unit((normals[faces]*weights[:,:,None]).sum(1))
        field[ids,3]=(hit-p[ids])@eye
        who[ids]=labels[faces]
    return field.reshape(*xyz.shape[:2],4),who.reshape(xyz.shape[:2])


def spans(field,light,w):
    a=field[:,:,:3]@unit(np.array(light,float))-w.get('threshold',.1)
    drop=(a[:,:-1]>0)&(a[:,1:]<=0)&(np.abs(np.diff(field[:,:,3]))<=w['max_jump'])
    return drop


def crossings(d,who,names):
    i,j=np.nonzero(d)
    return dict(Counter(names[who[y,x]]+' / '+names[who[y,x+1]] for y,x in zip(i,j)))


def inspect(source,geo,records,windows):
    dst=tr.util.concatenate(list(geo.values()))
    normal,_=boundary_samples(geo,records)
    source_tree,tree=engine(source),engine(dst)
    names=[];labels=[]
    for k,m in geo.items():
        e,mapped=rim_edges(m,records[k])
        labels.extend(len(names)+(e>=0).astype(int))
        names.extend([k,k+' [rim]'])
    labels=np.array(labels)
    sn=source.vertex_normals[source.faces]
    result={}
    for row in windows:
        w=row['window']
        p,eye=rays(w)
        ref,_=sample_field(source,source_tree,p,eye,sn,np.zeros(len(source.faces),int))
        dst_field,index=sample_field(dst,tree,p,eye,normal,labels)
        both=np.isfinite(dst_field[:,:,3])&np.isfinite(ref[:,:,3])
        extra=np.isfinite(dst_field[:,:,3])&~both
        dot=(ref[both,:3]*dst_field[both,:3]).sum(1)
        turns=np.rad2deg(np.arccos(np.clip(dot,-1,1)))
        depth=np.abs(ref[both,3]-dst_field[both,3])
        def owners(q):return dict(Counter(names[i] for i in index[q] if i>=0))
        lights=[]
        for light in w['lights']:
            orig,now=spans(ref,light,w),spans(dst_field,light,w)
            # Always retain each layer even if the single-crossing metric cannot be computed.
            lights.append(dict(reference=orig.sum(1).tolist(),candidate=now.sum(1).tolist(),
                               interfaces=crossings(now,index,names)))
        result[row['name']]=dict(visible=owners(both),exterior_extra=owners(extra),
            depth_p95=float(np.percentile(depth,95)) if len(depth) else None,
            angle_p95=float(np.percentile(turns,95)) if len(turns) else None,lights=lights)
    return result
