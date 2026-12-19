# Besiege LowPoly | Copyright (c) 2026 xsd
"""Inspect the actual split between ID73 sheets and their walls."""
import numpy as np


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-25)


def corner_normals(mesh, grid):
    """Area sums per sheet, without averaging across walls or adjacent skins.

    The affine inverse-transpose applied to an area vector commutes with
    the face sum up to one common scalar. Vertices must be in scene space.
    """
    w,h=grid
    n=(w+1)*(h+1)
    xyz=np.asarray(mesh.triangles,dtype=float)
    face=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    out=np.repeat(unit(face)[:,None],3,axis=1)
    if len(mesh.vertices)!=2*n:
        return out
    f=np.asarray(mesh.faces)
    sheet=(f.min(axis=1)//n)==(f.max(axis=1)//n)
    accum=np.zeros_like(mesh.vertices,dtype=float)
    np.add.at(accum,f[sheet].ravel(),np.repeat(face[sheet],3,axis=0))
    out[sheet]=unit(accum)[f[sheet]]
    return out


def boundary_samples(geo,records):
    normals=[]
    owners=[]
    for i,(key,mesh) in enumerate(geo.items()):
        normals.append(corner_normals(mesh,records[key]['grid']))
        owners.append(np.full(len(mesh.faces),i,dtype=int))
    return np.concatenate(normals),np.concatenate(owners)


def hits(tree,mesh,normals,owners,origins,directions):
    """Evaluate interpolated vertex normals exactly at the first visible triangle."""
    from trimesh.triangles import points_to_barycentric
    points,ids,tri=tree.intersects_location(origins,directions,multiple_hits=False)
    labels=np.full(len(origins),-1,dtype=int)
    output=np.full_like(origins,np.nan,dtype=float)
    if len(ids):
        labels[ids]=owners[tri]
        weights=points_to_barycentric(mesh.triangles[tri],points)
        output[ids]=unit((normals[tri]*weights[...,None]).sum(1))
    return output,labels



def inspect_boundaries(tree, mesh, geo, records, paths, frames, eligible, local_dst):
    """Probe visible boundaries at two widths. A depth loss is a separate finding."""
    pos,normal,across,radius,weight,segment=frames
    result=dict(tested=0, paired=0, p95_deg=None, jumps=[], interruptions=[])
    boundary=np.zeros(len(pos),bool)
    for _,_,_,_,edge,a,b in paths:
        boundary[a:b]=edge
    ids=np.flatnonzero(eligible & boundary)
    if not len(ids):
        return result
    result['tested']=len(ids)
    normals,owners=boundary_samples(geo,records)
    names=list(geo)
    delta=across[ids]*radius[ids,None]
    starts=pos[ids]+normal[ids]*mesh.scale*1.5
    origins=(starts[:,None]+delta[:,None]*np.array([-.45,-.12,.12,.45])[None,:,None]).reshape(-1,3)
    rays=-np.repeat(normal[ids],4,axis=0)
    n,who=hits(tree,mesh,normals,owners,origins,rays)
    # Compare normals facing the same observer, including mirrored parts.
    n[(n*rays).sum(1)>0]*=-1
    n=n.reshape(-1,4,3)
    who=who.reshape(-1,4)
    angles=np.degrees(np.arccos(np.clip((n[:,:2]*n[:,3:1:-1]).sum(-1),-1,1)))
    pair=(who[:,:2]!=who[:,3:1:-1]) & (who[:,:2]>=0) & (who[:,3:1:-1]>=0)
    pair &= np.isfinite(angles) & local_dst[ids,None]
    # Prefer nearest cross-sheet pair so smooth global curvature contributes less.
    pick=pair[:,1].astype(int)
    rows=np.arange(len(ids))
    chosen=pair.any(1)
    turn=np.full(len(pos),-1.)
    turn[ids[chosen]]=angles[rows,pick][chosen]
    parts=np.full((len(pos),2),-1,int)
    parts[ids]=np.stack([who[rows,pick],who[rows,3-pick]],axis=1)
    result['paired']=int(chosen.sum())
    if chosen.any():
        result['p95_deg']=float(np.percentile(turn[turn>=0],95))
    for key,side,axis,index,edge,a,b in paths:
        if not edge:
            continue
        for field,mask in [('jumps',turn[a:b]>9.),
                           ('interruptions',eligible[a:b] & ~local_dst[a:b])]:
            samples=np.flatnonzero(mask)+a
            gaps=(np.diff(samples)>1)|(np.diff(segment[samples])>1)
            for run in np.split(samples,np.flatnonzero(gaps)+1):
                if len(run)<3 or weight[run].sum()<.12*weight[a:b].sum():
                    continue
                j=run[np.argmax(turn[run])] if field=='jumps' else run[len(run)//2]
                row=dict(part=key,side=side,axis=axis,index=index,samples=len(run),
                         span=float(weight[run].sum()),point=pos[j],normal=normal[j],
                         across=across[j],radius=float(radius[j]))
                if field=='jumps':
                    row.update(parts=[names[i] for i in parts[j]],peak_deg=float(turn[j]),
                               mean_deg=float(turn[run].mean()))
                result[field].append(row)
    for key in ('jumps','interruptions'):
        result[key].sort(key=lambda r:-r['span']*r.get('mean_deg',1.))
    return result
