# Besiege LowPoly | Copyright (c) 2026 xsd
"""Disjoint source normals and highlight-transition checks for the V6 visual audit."""
import numpy as np
import trimesh as tr
from hybridfit.light_lines import compare
from parts import digest

def corner_mesh(src, normals):
    n=np.asarray(normals,float)
    if n.shape!=src.triangles.shape or not np.isfinite(n).all() or (np.linalg.norm(n,axis=2)<1e-8).any():
        raise ValueError('Invalid source corner normals')
    m=tr.Trimesh(src.triangles.reshape(-1,3),np.arange(n.size//3).reshape(-1,3),process=False)
    m.vertex_normals=tr.unitize(n.reshape(-1,3))
    return m

def evaluate(src,dst,windows):
    results={}
    if not windows:raise ValueError('Missing light windows')
    for row in windows:
        name=row['name']
        args=dict(row['window'])
        fraction,limit=row['min_fraction'],row['max_shift']
        if not name or name in results or not 0<fraction<=1 or not np.isfinite(limit) or limit<=0:
            raise ValueError('Invalid light review contract')
        dirs=tr.unitize(np.asarray(args['lights'],float))
        if len(dirs)<2 or len(np.unique(dirs.round(6),axis=0))!=len(dirs):
            raise ValueError('Supply distinct fit and withheld lights')
        r=compare(src,dst,**args)
        flags=[]
        for i,s in enumerate(r['lights']):
            s['withheld']=i==len(dirs)-1
            if s['paired']<fraction*s['columns']:flags.append([i,'insufficient pairs'])
            if s['missing'] or s['extra'] or s['candidate_multiple'] or s['reference_multiple']:
                flags.append([i,'review crossing counts'])
            if s['error'] and s['error']['peak']>limit:flags.append([i,'peak shift'])
        if r['missing_hits'] or r['extra_hits']:flags.append([None,'coverage'])
        results[name]=dict(measured=r,review=flags,contract=row)
    return results

def run(root,src,dst,cfg):
    sha=cfg.get('corner_normals_sha256')
    if sha:
        p=root/'input/corner_normals.npy'
        if digest(p)!=sha:raise ValueError('Source corner normals changed')
        src=corner_mesh(src,np.load(p,allow_pickle=False))
    rows=evaluate(src,dst,cfg['light_windows'])
    # A one-crossing contract can fail even on an exact copy of a multilayer source.
    # Preserve all original flags. The control distinguishes this from a new mismatch.
    control=evaluate(src,src,cfg['light_windows'])
    ambiguous={k:v['review'] for k,v in control.items() if v['review']}
    return dict(source='corner' if sha else 'recomputed proxy',candidate='per-piece mesh proxy',
                reference_self_review=ambiguous,
                candidate_only=[k for k,v in rows.items() if v['review'] and k not in ambiguous],
                review=[k for k,v in rows.items() if v['review']],windows=rows)


def split_display(geo,records):
    """Retain every replay triangle but unshare wall corners from the two faces."""
    from paired_views import rim_edges
    meshes=[]
    for key,m in geo.items():
        edges,mapped=rim_edges(m,records[key])
        if not mapped:
            meshes.append(m.copy())
            continue
        for mask in (edges<0,edges>=0):
            if not mask.any():continue
            part=tr.Trimesh(m.vertices,m.faces[mask],process=False)
            part.remove_unreferenced_vertices()
            meshes.append(part)
    return tr.util.concatenate(meshes)

def unplanned(records,cfg):
    """Enumerate all shared solver edges before closing an author draft."""
    from quality_cycle import inspect_design
    groups,islands,_=inspect_design(records,cfg)
    registry={}
    for name,group in islands.items():
        sp=records[name]['spec']
        for j,mid in enumerate(sp['mids']):
            a,b=sorted(tuple(sp['nodes'][k]) for k in (j,(j+1)%4))
            registry.setdefault((group,a,b,tuple(mid)),[]).append(f'{name}/{j}')
    return [sorted(edge) for edge in registry.values() if len(edge)>1 and sorted(edge) not in groups.values()]
