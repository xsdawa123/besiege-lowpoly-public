# Besiege LowPoly | Copyright (c) 2026 xsd
"""Reference-anchored screen-space shading checks. No panel-edge eligibility."""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine
from shading import unit, boundary_samples


def frame(win):
    z=unit(np.asarray(win['eye'],float))
    y=unit(np.cross(z,win['scan']))
    x=np.cross(y,z)
    h,w=win.get('columns',41),win.get('samples',257)
    if min(h,w)<3 or min(win['width'],win['height'])<=0 or np.linalg.norm(x)<.99:
        raise ValueError('Invalid light frame')
    p=(np.asarray(win['center']) + np.linspace(-.5,.5,h)[:,None,None]*win['height']*y
       + np.linspace(-.5,.5,w)[None,:,None]*win['width']*x)
    if not np.isfinite(p).all():raise ValueError('Nonfinite frame')
    return p,z,(win['height']/(h-1),win['width']/(w-1))


def scene(geo,records=None):
    if records is None:
        return geo,engine(geo),geo.vertex_normals[geo.faces],np.zeros(len(geo.faces),bool)
    mesh=tr.util.concatenate(list(geo.values()))
    wall=[]
    for k,m in geo.items():
        w,h=records[k]['grid']
        n=(w+1)*(h+1)
        wall.append((m.faces.min(1)//n != m.faces.max(1)//n)
                    if len(m.vertices)==2*n else np.zeros(len(m.faces),bool))
    return mesh,engine(mesh),boundary_samples(geo,records)[0],np.concatenate(wall)


def scan(data,f):
    m,tree,normals,wall=data
    grid,z,_=f
    p=grid.reshape(-1,3)
    span=m.scale*2+np.linalg.norm(m.bounds.mean(0)-p.mean(0))
    a,i,t=tree.intersects_location(p+z*span,np.broadcast_to(-z,p.shape).copy(),multiple_hits=False)
    field=np.full((len(p),5),np.nan)
    if len(i):
        b=tr.triangles.points_to_barycentric(m.triangles[t],a)
        n=unit((normals[t]*b[:,:,None]).sum(1))
        n[n@z<0]*=-1
        field[i,:3]=n
        field[i,3]=(a-p[i])@z
        field[i,4]=wall[t]
    return field.reshape(*grid.shape[:2],5)


def compare(a,b,pitch):
    """Separate genuine source folds, false jumps, missing edges and exposed walls.

    Keep both image axes. A ray that disappears costs the maximum normal
    error, rather than silently shrinking the region. No adaptive refitting.
    """
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=5:raise ValueError('Mismatched grids')
    src,dst=[np.isfinite(v[:,:,:4]).all(2) for v in (a,b)]
    if not src.any():raise ValueError('Empty reference')
    common=src&dst
    error=np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)
    err=np.where(common,error,2)[src]
    rows=[]
    for axis,step in enumerate(pitch):
        if not np.isfinite(step) or step<=0:raise ValueError('Invalid pitch')
        def pair(x):
            return (x[1:],x[:-1]) if axis==0 else (x[:,1:],x[:,:-1])
        def angle(x):
            u,v=pair(x[:,:,:3])
            return np.degrees(np.arccos(np.clip((u*v).sum(-1),-1,1)))
        va,vb=angle(a),angle(b)
        keep=np.logical_and(*pair(src))
        present=np.logical_and(*pair(dst))
        smooth=keep&(va<9)&(abs(np.diff(a[:,:,3],axis=axis))<2*step)
        crease=keep&(va>=25)
        extra=np.where(present,np.maximum(vb-va,0),180.)
        wall=np.logical_or(*pair(b[:,:,4]==1))
        high=smooth&(extra>9)&present
        rows.append(dict(smooth=int(smooth.sum()),lost=int((smooth&~present).sum()),
                         excess=float(extra[smooth].sum()),jumps=int(high.sum()),
                         wall_jumps=int((high&wall).sum()),source_creases=int(crease.sum()),
                         weak_creases=int((crease&(~present|(vb<9))).sum())))
    return dict(missing=int((src&~dst).sum()),filled=int((~src&dst).sum()),
                normal_chord=float(err.mean()),axes=rows,
                **{k:sum(row[k] for row in rows) for k in rows[0]})


def review(reference,models,windows):
    scenes=[scene(reference),*[scene(*pair) for pair in models]]
    results={}
    issues={}
    for entry in windows:
        key=entry['name']
        if key in results:raise ValueError('Duplicate light window')
        f=frame(entry['window'])
        a,*bs=[scan(sc,f) for sc in scenes]
        r=[compare(a,b,f[2]) for b in bs]
        results[key]=dict(window=entry['window'],results=r)
        last=r[-1]
        flags=[k for k in ('missing','filled','jumps','weak_creases') if last[k]]
        if last['smooth']==0:flags.append('no smooth coverage')
        if len(r)==2:
            for k in ('normal_chord','excess','wall_jumps','lost','jumps','weak_creases','missing','filled'):
                if last[k]>r[0][k]:flags.append('regression '+k)
        if flags:issues[key]=flags
    return results,issues


def checkpoint(root,cfg,geo,records,baseline):
    from paired_views import snapshot
    from parts import digest
    from curve_review import corner_mesh
    from optics import raw_mesh
    path=root/'input/corner_normals.npy'
    if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Stale reference normals')
    source=corner_mesh(raw_mesh(root),np.load(path,allow_pickle=False))
    models=[] if baseline is None else [snapshot(baseline)]
    return review(source,models+[(geo,records)],cfg['relief_windows'])
