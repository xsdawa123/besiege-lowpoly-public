# Besiege LowPoly | Copyright (c) 2026 xsd
"""Independent relief triage for every measured part, including hidden feature edges."""
import numpy as np
import trimesh as tr
from relief_sections import inspect
from detail_review import choose


def windows(mesh):
    # Surface area weights avoid aiming at the most subdivided corner.
    triangles=mesh.triangles
    weights=mesh.area_faces
    if weights.sum()<=0:raise ValueError('Empty part')
    center=mesh.centroid
    v=triangles-center
    moment=np.einsum('kij,kil,k->jl',v,v,weights)
    values,axes=np.linalg.eigh(moment)
    if values[1]<=1.e-12*values[-1]:raise ValueError('No stable projection')
    extent=mesh.vertices@axes
    mid=(extent.min(0)+extent.max(0))*.5@axes.T
    spans=np.ptp(extent,axis=0)
    for j in (1,2):
        for sign in (1,-1):
            yield dict(name=str(sign*j),window=dict(eye=sign*axes[:,0],scan=axes[:,j],
                center=mid,width=spans[j]*1.04,height=spans[3-j]*.94,columns=23,samples=128))


def survey(root,source,geo,cfg,prior=None):
    rows={}
    with np.load(root/'inventory/faces.npz') as f:
        mapping={k:f[k] for k in f.files if k in ('group','material','piece','island','patch')}
    if len(mapping['group'])!=len(source.faces):raise ValueError('Different source face index')
    for task in cfg.get('detail_checks',[]):
        name=task['name']
        if not name or name in rows:raise ValueError('Need distinct part labels')
        mask=choose(mapping,task['select'])
        part=tr.Trimesh(source.vertices,source.faces[mask],process=False)
        part.remove_unreferenced_vertices()
        def selected(group,old):
            keys=set(task.get('baseline_nodes' if old else 'nodes',task.get('nodes',[])))
            for prefix in task.get('prefixes',[]):
                keys.update(k for k in group if k.split('_')[0]==prefix)
            if not keys or keys-set(group):raise ValueError('Unknown part selection')
            return tr.util.concatenate([group[k] for k in sorted(keys)])
        try:
            models=[selected(geo,False)]
            if prior is not None:models.insert(0,selected(prior,True))
            views=inspect(part,models,list(windows(part)))
            for d in views.values():
                for r in d['results']:
                    r['problem_columns']=[x['index'] for x in r.pop('rows') if x['missing'] or x['extra']]
            rows[name]=dict(views=views)
        except ValueError as error:
            rows[name]=dict(unverified=str(error))
    return rows


def issues(rows):
    result={}
    for part,record in rows.items():
        if 'unverified' in record:
            result[part]=record['unverified']
            continue
        flags={}
        for direction,data in record['views'].items():
            r=data['results'][-1]
            problems=list(data['regressed'])
            if r['mean'] is None:problems.append('no hits')
            if r['missing'] or r['extra']:problems.append('check step sequence')
            if problems:flags[direction]=problems
        if flags:result[part]=flags
    return result
