# Besiege LowPoly | Copyright (c) 2026 xsd
"""Grow source-defined detail checks into visible supporting surface checks."""
import numpy as np
import trimesh as tr
from detail_review import choose
from part_relief import windows
from fixed_light import frame,scan,scene,compare
from shading import unit


def surround(part):
    # Pad all four sides; a long thin feature needs space across its narrow axis too.
    for entry in windows(part):
        if abs(int(entry['name']))!=2:continue
        w=entry['window'].copy()
        pad=.42*max(w['width'],w['height'])
        w.update(width=w['width']+2*pad,height=w['height']+2*pad,columns=73,samples=117)
        yield w


def visible(reference,tree,mask):
    part=tr.Trimesh(reference.vertices,reference.faces[mask],process=False)
    part.remove_unreferenced_vertices()
    best=None
    for w in surround(part):
        p,z,_=frame(w)
        span=2*reference.scale
        rays=tree.intersects_first(p.reshape(-1,3)+span*z,np.broadcast_to(-z,(p.size//3,3)).copy())
        owned=(rays>=0)&mask[rays]
        hits=int(owned.sum())
        if not hits:continue
        # Keep the outward observation with highest visible detail coverage.
        if best is None or hits>best[0]:best=(hits,w,rays)
    if best is None or best[0]<32:
        # Principal axis foreshortening: turn toward the dominant face normals.
        n=part.face_normals
        _,basis=np.linalg.eigh((n.T*part.area_faces)@n)
        for z in [basis[:,-1],-basis[:,-1],basis[:,-2],-basis[:,-2]]:
            x=unit(np.cross(z,np.eye(3)[np.argmin(abs(z))]))
            y=np.cross(z,x)
            axes=np.stack([x,y,z])
            points=part.vertices@axes.T
            center=.5*(points.max(0)+points.min(0))@axes
            a,b=np.ptp(points,axis=0)[:2]
            pad=.84*max(a,b)
            w=dict(center=center,eye=z,scan=x,width=a+pad,height=b+pad,columns=73,samples=117)
            p,z,_=frame(w)
            rays=tree.intersects_first(p.reshape(-1,3)+span*z,np.broadcast_to(-z,(p.size//3,3)).copy())
            hits=int(((rays>=0)&mask[rays]).sum())
            if hits and (best is None or hits>best[0]):best=(hits,w,rays)
    return best


def compare_parts(root,reference,models,checks):
    with np.load(root/'inventory/faces.npz') as f:
        mapping={k:f[k] for k in f.files if k in ('group','material','piece','island','patch')}
    if len(mapping['group'])!=len(reference.faces):raise ValueError('Source face indexing changed')
    masks={c['name']:choose(mapping,c['select']) for c in checks}
    if len(masks)!=len(checks):raise ValueError('Duplicate part name')
    sc=scene(reference)
    others=[scene(*m) for m in models]
    report={}
    issues={}
    for name,mask in masks.items():
        kept=visible(reference,sc[1],mask)
        if kept is None:
            report[name]=dict(unverified='No visible feature in source probes')
            issues[name]=['unverified']
            continue
        count,window,rays=kept
        neighbours={}
        valid=rays[(rays>=0)&~mask[rays]]
        for k,m in masks.items():
            n=int(m[valid].sum())
            if n:neighbours[k]=n
        f=frame(window)
        ref=scan(sc,f)
        scores=[compare(ref,scan(s,f),f[2]) for s in others]
        report[name]=dict(window=window,visible_samples=count,other_hits=len(valid),
                          co_visible=neighbours,results=scores)
        flags=[]
        if not len(valid):flags.append('no visible surrounding surface')
        if len(scores)==2:
            flags.extend(k for k in ('lost','missing','filled','jumps','wall_jumps','normal_chord','excess','weak_creases')
                         if scores[1][k]>scores[0][k])
        if flags:issues[name]=flags
    return report,issues


def checkpoint(root,cfg,geo,records,baseline):
    from paired_views import snapshot
    from parts import digest
    from curve_review import corner_mesh
    from optics import raw_mesh
    path=root/'input/corner_normals.npy'
    if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Stale reference normals')
    src=corner_mesh(raw_mesh(root),np.load(path,allow_pickle=False))
    models=[] if baseline is None else [snapshot(baseline)]
    return compare_parts(root,src,models+[(geo,records)],cfg['detail_checks'])
