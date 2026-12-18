# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Independent first hits of the scoped original, baseline and proposed replacement."""
import numpy as np,trimesh as tr
from .ray import engine,cast
from .primitive import unit,basis

def measure(src,ref,new):
    mats=[tr.Trimesh(a.reshape(-1,3),np.arange(a.size//3).reshape(-1,3),process=False) for a in (src,ref,new)]
    scenes=list(map(engine,mats))
    pts=src.reshape(-1,3)
    center=pts.mean(0)
    axes=np.linalg.eigh(np.cov(pts.T))[1].T
    views=np.vstack([np.eye(3),np.array([[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]])/np.sqrt(3)])@axes
    cloud=np.vstack([m.vertices for m in mats])-center
    diag=mats[0].scale
    stats=[]
    for axis in views:
        plane=basis(axis)
        extent=cloud@plane.T
        a,b=extent.min(0),extent.max(0)
        size=np.clip(np.ceil((b-a)/(b-a).max()*168),54,168).astype(int)
        u=np.array(np.meshgrid(*[(np.arange(n)+.5)/n for n in size])).reshape(2,-1).T
        grid=(a+(b-a)*u)@plane+center
        for sign in [1,-1]:
            v=np.broadcast_to(axis*sign,grid.shape).copy()
            truth,old,next_=[cast(s,grid-diag*2*v,v) for s in scenes]
            ok=np.isfinite(truth[:,0])
            row=[]
            for c in [old,next_]:
                hits=np.isfinite(c[:,0]);both=hits&ok
                if not both.any():raise ValueError('empty projection')
                ds=np.linalg.norm(c[both]-truth[both],axis=1)
                row.append([both.sum()/(hits|ok).sum(),ds.mean()/diag])
            stats.append(row)
    stats=np.asarray(stats)
    drop=stats[:,0,0]-stats[:,1,0]
    inc=stats[:,1,1]-stats[:,0,1]
    return dict(mean_iou=stats[:,:,0].mean(0).tolist(),worst_drop=float(max(drop)),
                mean_depth=stats[:,:,1].mean(0).tolist(),worst_depth_increase=float(max(inc)),
                passed=bool(drop.mean()<=.005 and max(drop)<=.025 and inc.mean()<=.002 and max(inc)<=.009))
