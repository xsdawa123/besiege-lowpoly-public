"""Probes from measured input features. Project the whole assembly, not only the owner."""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine,cast
from autoview import unit

def probes(raw,mesh,plan):
    trees=[engine(m) for m in (raw,mesh)]
    out=[]
    for row in plan:
        start,end=map(np.asarray,[row['from'],row['to']])
        axis=unit(end-start);length=np.linalg.norm(end-start)
        perp=unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
        across=np.cross(perp,axis)
        u,v=np.meshgrid(np.linspace(-1,1,7),np.linspace(-1,1,7))
        ok=u*u+v*v<=1
        origins=start+row['radius']*(np.outer(u[ok],perp)+np.outer(v[ok],across))
        def travel(tree):
            target=cast(tree,origins,np.broadcast_to(axis,origins.shape).copy())
            return np.minimum(length,np.where(np.isfinite(target[:,0]),(target-origins)@axis,np.inf))
        a,b=map(travel,trees)
        n=len(a)//2
        failed=abs(a[n]-b[n])>row['tolerance'] or np.quantile(abs(a-b),.75)>row['tolerance']
        out.append(dict(name=row['name'],points=len(a),source=a[n],actual=b[n],p75=np.quantile(abs(a-b),.75),failed=bool(failed)))
    return out

def bottom(a,g,ref,frozen=None):
    # Automatically generated independent azimuths probe the underside and both shoulders.
    guide=frozen or a
    raw=guide.actual()[0]
    shell=tr.util.concatenate([g[k] for k in a.pos+a.neg])
    L=guide.size
    base=np.median(raw[:,0,:,1])
    yt=np.quantile(raw[:,-1,:,1],.72)
    c=(raw.min((0,1,2))+raw.max((0,1,2)))*.5;c[0]=guide.mid
    # End the sweep one sample before the deliberate front opening.
    path=raw[:,0].reshape(-1,3)[:,[0,2]]-[0,c[2]]
    phi=np.unwrap(np.arctan2(path[:,0],-path[:,1]))
    az=np.linspace(phi[0],phi[-1],161)[2:-2]
    result=[]
    trees=[engine(m) for m in [ref,shell]]
    for sign in (1,-1):
        for tag,lo,hi in [('lower',.035,.14),('shoulder',.18,.68)]:
            y=base+np.linspace(lo,hi,23)*(yt-base)
            z,x=np.meshgrid(az,y)
            normal=np.c_[sign*np.sin(z.ravel()),np.zeros(z.size),-np.cos(z.ravel())]
            origins=c+normal*ref.scale
            origins[:,1]=x.ravel()
            hits=[cast(t,origins,-normal) for t in trees]
            d=np.array([np.sum((h-c)*normal,axis=-1) for h in hits])
            ok=np.isfinite(d)&(d>0)
            err=abs(d[0]-d[1])[ok.all(0)]
            if not len(err):raise ValueError('no common visible points')
            result.append(dict(side=sign,region=tag,matched=len(err),missing=int((ok[0]&~ok[1]).sum()),
                               mean=err.mean(),p95=np.quantile(err,.95),step=L))
    return result
