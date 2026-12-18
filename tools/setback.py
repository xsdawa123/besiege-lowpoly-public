# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Measure signed setback of a boundary on isolated geometry. Dimensions in source units."""
from pathlib import Path
import argparse
import trimesh as tr
import numpy as np
from parts import partition,read,write,digest

def sample(tri,spec):
    side,front=np.asarray([spec['across'],spec['out']],float)
    basis=np.array([side,front])
    if not np.allclose(basis@basis.T,np.eye(2),atol=1e-6):raise ValueError('Directions must be orthonormal')
    p=(tri-spec.get('origin',[0,0,0]))@basis.T
    x=p[:,:,0];z=p[:,:,1];out=[]
    for station in spec['stations']:
        d=x-station
        i,j=np.nonzero((d<0)!=(np.roll(d,-1,axis=1)<0))
        k=(j+1)%3
        on=z[np.isclose(d,0,atol=1e-8,rtol=0)]
        pts=np.r_[on,z[i,j]+(z[i,k]-z[i,j])*d[i,j]/(d[i,j]-d[i,k])]
        if not len(pts):raise ValueError(f'{spec["name"]}: empty cross section at {station}')
        out.append(float(pts.max()))
    return np.asarray(out)

def setback(a,indices):
    l,m,r=indices
    if not 0<=l<m<r<len(a):raise ValueError('Need ordered shoulder, center and shoulder indices')
    return float((a[l]+a[r])/2-a[m])

def check(project,model,config,dest):
    rows,parts=partition(project/'inventory',project/'plan.json')
    data=np.load(project/'input/mesh.npz')
    tri=data['v'][data['f']]
    group=np.repeat(np.arange(len(data['offsets'])-1),np.diff(data['offsets']))
    scene=tr.load(model,force='scene',process=False)
    result=dict(model=digest(model),config=digest(config),checks=[])
    for c in read(config):
        if not np.all(np.diff(c['stations'])>0):raise ValueError('Sort station coordinates')
        sel=np.isin(parts,c['parts'])
        if 'groups' in c:sel&=np.isin(group,c['groups'])
        names={n for k in c['parts'] for n in rows[k]['units']}
        meshes=[]
        for n in sorted(names):
            pose,key=scene.graph[n]
            meshes.append(scene.geometry[key].copy().apply_transform(pose).triangles)
        a=sample(tri[sel],c);b=sample(np.concatenate(meshes),c)
        sa,sb=[setback(x,c['shoulders']) for x in (a,b)]
        err=float(np.abs(a-b).max())
        same=bool(sa*sb>0 or abs(sa)<1e-8)
        result['checks'].append(dict(name=c['name'],source=a.tolist(),candidate=b.tolist(),source_setback=sa,model_setback=sb,max_error=err,passed=same and err<=c['max_error'] and abs(sa-sb)<=c['max_delta']))
    write(dest,result)
    return bool(result['checks']) and all(r['passed'] for r in result['checks'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['project','model','config','dest']:p.add_argument(n,type=Path)
    a=p.parse_args()
    if not check(**vars(a)):raise SystemExit(2)
