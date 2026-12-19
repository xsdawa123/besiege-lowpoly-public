# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Source-only feedback for the builder. Never accepts a reference model."""
from pathlib import Path
import shutil
import argparse, hashlib
import numpy as np
import trimesh as tr
from scipy.spatial import cKDTree
from autoview import select, frame
from hybridfit.codec import read_bsg, checked, sample, load, dump, Spec
from hybridfit.ray import engine
from parts import partition

def straight_triangle(sp,factor,mesh):
    """Canonical six corners only for straight collapsed triangular grids."""
    u=checked(sp)
    if u.quad or not u.straight:raise ValueError('not a straight triangle')
    p,n=u.grid()
    d=u.linear.astype(float)@n[0,0].astype(float)*u.h
    q=np.asarray(sp.nodes)
    hull=tr.convex.convex_hull(np.vstack([q+d,q-d])/factor)
    probes=np.vstack([mesh.vertices,mesh.triangles_center])
    if len(hull.vertices)!=6 or tr.proximity.closest_point_naive(hull,probes)[1].max()>1e-5 or abs(hull.volume-mesh.volume)>1e-4*hull.volume:
        raise ValueError('non-prismatic triangular surface')
    return hull

def readback(folder):
    saved=load(folder/'skins.json')
    meshes=[]
    names=[]
    for (name,row),(_,spec) in zip(saved['records'].items(), read_bsg(folder/'skins.blocks.xml'), strict=True):
        before=checked(Spec(**row['spec'])).mesh()[0]
        after=checked(spec).mesh()[0]
        if before.shape!=after.shape or not np.allclose(before,after,atol=1e-6,rtol=0):
            raise ValueError('XML differs from authoring controls '+name)
        if spec.thickness!=10:
            raise ValueError('expected thickness 10 '+name)
        m=sample(spec,saved['game_units_per_source'])
        if m.volume<0:m.invert()
        if not m.is_volume and row['kind']=='prism3':m=straight_triangle(spec,saved['game_units_per_source'],m)
        if not m.is_volume:raise ValueError('invalid solid '+name)
        names.append(name)
        meshes.append(m)
    if not meshes:raise ValueError('empty')
    return meshes,names

def trace(r,origin,n):
    p,i,t=r.intersects_location(origin,np.broadcast_to(n,origin.shape).copy(),multiple_hits=False)
    a=np.full_like(origin,np.nan)
    a[i]=p
    f=np.full(len(origin),-1,int)
    f[i]=t
    return a,f

def views(orig,model,density,key):
    ax,warnings=frame(orig.triangles)
    center=orig.bounds.mean(0)
    step=sorted(np.ptp((orig.vertices-center)@ax.T,0))[1]/density
    if not np.isfinite(step) or step<=0:raise ValueError('check mesh extents and density')
    rays=[engine(x) for x in (orig,model)]
    points=[[],[]]
    faces=[[],[]]
    for n in select(orig.triangles,ax,key):
        x=np.cross(n,np.eye(3)[np.argmin(abs(n))])
        x/=np.linalg.norm(x)
        y=np.cross(n,x)
        uv=(np.vstack((orig.vertices,model.vertices))-center)@np.stack([x,y]).T
        # Extend coverage without shifting the same source rays between revisions.
        lo=np.floor(uv.min(0)/step)
        hi=np.ceil(uv.max(0)/step)
        if np.prod(hi-lo+1)>5e6:raise ValueError('check scale and outliers')
        u,v=[np.arange(l,h+1)*step for l,h in zip(lo,hi)]
        p=(center+u[:,None,None]*x+v[None,:,None]*y).reshape(-1,3)
        for d in (n,-n):
            origin=p-max(orig.scale,model.scale)*2*d
            for j,r in enumerate(rays):
                a,f=trace(r,origin,d)
                mask=f>=0
                points[j].append(a[mask])
                faces[j].append(f[mask])
    return [np.vstack(x) for x in points],[np.concatenate(x) for x in faces],step,warnings

def report(src,cand,source_ids,labels,unit_ids,names,density,key):
    (a,b),(f,g),step,warnings=views(src,cand,density,key)
    da,i=cKDTree(b).query(a,workers=4)
    db,j=cKDTree(a).query(b,workers=4)
    group=np.r_[source_ids[f],source_ids[f[j]]]
    units=np.r_[unit_ids[g[i]],unit_ids[g]]
    xyz=np.vstack((a,a[j]))
    delta=np.vstack((a-b[i],a[j]-b))
    dist=np.r_[da,db]
    def stats(mask):
        if not mask.any():return {'hits':0}
        err=dist[mask]
        return dict(hits=len(err),mean=float(err.mean()),p95=float(np.quantile(err,.95)),
                    median_source_minus_skin=np.median(delta[mask],0).tolist(),
                    energy=float(np.square(np.minimum(err,step*8)).sum()))
    def rows(ids,keys):
        return sorted((dict(name=k,**stats(ids==t)) for t,k in enumerate(keys)),
                      key=lambda q:-q.get('energy',0))
    cells,rev=np.unique(np.floor((xyz-src.bounds[0])/(step*10)).astype(int),axis=0,return_inverse=True)
    rev=rev.ravel()
    energy=np.bincount(rev,np.minimum(dist,step*8)**2)
    hot=[]
    for c in np.argsort(-energy)[:24]:
        mask=rev==c
        hot.append(dict(center=xyz[mask].mean(0).tolist(),
                        part=labels[np.bincount(group[mask]).argmax()],
                        unit=names[np.bincount(units[mask]).argmax()],**stats(mask)))
    return dict(step=step,warnings=warnings,seed=key,
        mean=float((da.mean()+db.mean())/2),p95=float((np.quantile(da,.95)+np.quantile(db,.95))/2),
        parts=rows(group,labels),skins=rows(units,names),hot=hot)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--density',type=int,default=185)
    parser.add_argument('--seed',default='fit')
    args=parser.parse_args()
    root,path,out=args.project,args.folder,args.out
    if args.density<=0:parser.error('density must be positive')
    if out.exists():parser.error('use a new output directory')
    data=np.load(root/'input/mesh.npz')
    src=tr.Trimesh(data['v'],data['f'],process=False)
    rows,ids=partition(root/'inventory',root/'plan.json')
    meshes,names=readback(path)
    cand=tr.util.concatenate(meshes)
    unit_ids=np.repeat(np.arange(len(names)),[len(m.faces) for m in meshes])
    union=tr.boolean.union(meshes,engine='manifold')
    shells=union.split(only_watertight=False)
    out.mkdir(exist_ok=False,parents=True)
    if (path/'units.json').exists():shutil.copyfile(path/'units.json',out/'units.json')
    scene=tr.Scene()
    for m,n in zip(meshes,names):scene.add_geometry(m,geom_name=n,node_name=n)
    scene.export(str(out/'all.glb'))
    s=report(src,cand,ids,[r['name'] for r in rows],unit_ids,names,args.density,args.seed)
    s.update(source_sha256=hashlib.sha256((root/'input/mesh.npz').read_bytes()).hexdigest(),
             assignment_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
             count=len(names),shells=[dict(volume=m.volume,box=m.bounds.tolist()) for m in shells],
             closed=bool(union.is_volume and len(shells)==1),
             xml=hashlib.sha256((path/'skins.blocks.xml').read_bytes()).hexdigest())
    dump(out/'residual.json',s)
    print('units',s['count'],'closed',s['closed'],'shells',len(shells),'step/mean/p95',s['step'],s['mean'],s['p95'])
    for q in s['hot'][:10]:print(q['part'],q['unit'],np.round(q['center'],4),'mean',round(q['mean'],4),'offset',np.round(q['median_source_minus_skin'],4))
    if not s['closed']:raise SystemExit(2)
if __name__=='__main__':main()
