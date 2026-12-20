# Besiege LowPoly | Copyright (c) 2026 xsd
"""Probe skin junctions from each adjoining face, with staggered first-hit grids."""
import numpy as np
from fixed_light import frame


def compare_depth(source, observed, limit):
    a,b = np.asarray(source,float),np.asarray(observed,float)
    ref,hit = np.isfinite(a),np.isfinite(b)
    if a.shape!=b.shape or not ref.any() or not np.isfinite(limit) or limit<=0:
        raise ValueError('Missing junction reference or invalid depth limit')
    valid=ref&hit
    diff=np.zeros_like(a)
    diff[valid]=b[valid]-a[valid]
    issue=ref&(~hit|(diff < -limit))
    return dict(tested=int(ref.sum()), missed=int((ref&~hit).sum()),
                behind=int((diff < -limit).sum()), ahead=int((diff > limit).sum()),
                filled=int((~ref&hit).sum()), lost=int(issue.sum()),
                first=np.argwhere(issue)[:10].tolist(),
                mean_absolute=float(abs(diff[valid]).mean()) if valid.any() else None)


def raster(mesh, grid, z, anchor):
    """Orthographic first hit by bounded barycentrics. Ignore edge-on triangles."""
    h,w=grid.shape[:2]
    origin=grid[0,0]
    i,j=grid[1,0]-origin,grid[0,1]-origin
    xy=(mesh.vertices-origin)@np.stack([i/(i@i),j/(j@j)],axis=1)
    d=(mesh.vertices-anchor)@z
    tri=xy[mesh.faces]
    lo=np.maximum(0,np.ceil(tri.min(1)-1e-8)).astype(int)
    hi=np.minimum([h-1,w-1],np.floor(tri.max(1)+1e-8)).astype(int)
    ids=np.flatnonzero((lo<=hi).all(1))
    out=np.full((h,w),-np.inf)
    for k in ids:
        (a,b),(c,e)=lo[k],hi[k]
        p,q,r=tri[k]
        u,v=q-p,r-p
        det=u[0]*v[1]-v[0]*u[1]
        if abs(det)<1.e-12:
            continue
        x=np.arange(a,c+1)[:,None]-p[0]
        y=np.arange(b,e+1)[None,:]-p[1]
        s=(x*v[1]-y*v[0])/det
        t=(y*u[0]-x*u[1])/det
        mask=(s>=-1e-10)&(t>=-1e-10)&(s+t<=1+1e-10)
        f,g,h0=d[mesh.faces[k]]
        patch=out[a:c+1,b:e+1]
        np.maximum(patch,f+(g-f)*s+(h0-f)*t,out=patch,where=mask)
    out[~np.isfinite(out)]=np.nan
    return out


def inspect(reference, models, windows):
    """A source-declared limit is mandatory. Preserve every view and phase."""
    if not models or not windows:
        raise ValueError('No candidates or windows')
    scenes=[reference,*models]
    output,issues={},{}
    for entry in windows:
        key=entry['name']
        if key in output:
            raise ValueError('Duplicate junction name')
        grid,z,_=frame(entry['window'])
        anchor=grid.mean((0,1))
        stages=[]
        for phase in (0,.5):
            p=grid if phase==0 else .5*(grid[1:,1:]+grid[:-1,:-1])
            scores=[raster(m,p,z,anchor) for m in scenes]
            results=[compare_depth(scores[0],s,entry['limit']) for s in scores[1:]]
            stages.append(dict(phase=phase,results=results))
        output[key]=dict(settings=entry,phases=stages)
        flags=[(s['phase'],name) for s in stages for name in ('lost','ahead','filled')
               if s['results'][-1][name]]
        if flags:
            issues[key]=flags
    return output,issues
