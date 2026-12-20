# Besiege LowPoly | Copyright (c) 2026 xsd
"""Search on complete transverse light profiles. Do not weld display normals."""
from dataclasses import replace
import numpy as np
import trimesh as tr
from hybridfit.codec import checked,sample
from hybridfit.ray import engine
from normal_trials import field,stripe_error,turn
from shading import unit,boundary_samples,corner_normals
from shared_edges import network
from flowlines import orientation


def profiles(rows,angles=(0.,-.45,.45)):
    p,n,x=[np.array([r[k] for r in rows],float) for k in ('point','normal','across')]
    radius=np.array([r['radius'] for r in rows])
    if not np.isfinite(radius).all() or np.any(radius<=0):
        raise ValueError('Invalid profile scale')
    # Pivot every ray at its corresponding surface sample.
    grid=p[:,None]+np.linspace(-1,1,65)[None,:,None]*radius[:,None,None]*x[:,None]
    return (np.tile(grid,(len(angles),1,1)),np.vstack([unit(n+t*x) for t in angles]),
            np.tile(n,(len(angles),1)),np.tile(x,(len(angles),1)),np.tile(radius,len(angles)))


def cost(ref,hit,n,x,r):
    lum,dark=stripe_error(ref,hit,n,x)
    a,b=turn(ref),turn(hit)
    good=np.isfinite(ref).all((1,2)) & (abs(ref[:,:,3]).max(1)<3*r)
    valid=np.isfinite(hit).all((1,2)) & (abs(hit[:,:,3]).max(1)<3*r)
    depth=np.abs(ref[:,:,3]-hit[:,:,3]).mean(1)/r
    return good&valid,np.column_stack((lum,dark,np.maximum(0,b-a)/90,depth)),a


def trial_gain(old,new):
    valid,a,angle=old
    now,b,_=new
    active=valid & (angle<12)
    if not active.any() or np.any(valid & ~now):return None
    delta=(a-b)[valid]
    # Keep all measured reference creases protected. Do not optimize away a step.
    if np.any(delta[:,:2]<-1e-5) or np.any(delta[:,2]<-.01) or np.any(delta[:,3]<-.05):return None
    gain=(a-b)[active].sum(axis=0)
    if gain[3]<-.01 or gain[0]<.001:return None
    return float(gain[:3]@[3,1,1]),int(((a[:,2]>.1)&(b[:,2]<=.1)&active).sum())


def propose(specs,geo,records,source,rows,eligible,factor):
    if not rows:return []
    fixed={p for group in network(specs) for p in group}
    scale=1.5*source.scale
    grid,dirs,n,x,r=profiles(rows)
    ref=field(source,engine(source),source.vertex_normals[source.faces],grid,dirs,scale)
    full=tr.util.concatenate(list(geo.values()))
    old=field(full,engine(full),boundary_samples(geo,records)[0],grid,dirs,scale)
    out=[]
    for k in sorted(set(eligible)&{a for row in rows for a in row['parts']}):
        s=specs[k]
        free=[i for i in range(4) if (k,i) not in fixed]
        if not free or len(s.nodes)!=4 or s.mask:continue
        lo,hi=geo[k].bounds
        # Include nearby panels' probes, even if the original hit was on another part.
        near=(((grid>=lo-2*r[:,None,None])&(grid<=hi+2*r[:,None,None])).all(2)).any(1)
        ix=np.flatnonzero(near)
        if not len(ix):continue
        prev=cost(ref[ix],old[ix],n[ix],x[ix],r[ix])
        if not (prev[0]&(prev[2]<12)).any():continue
        sub={a:v for a,v in geo.items() if a!=k}
        bg=tr.util.concatenate(list(sub.values()))
        base=field(bg,engine(bg),boundary_samples(sub,records)[0],grid[ix],dirs[ix],scale)
        points=np.asarray(s.nodes,float)
        spans=np.roll(points,-1,0)-points
        normal=unit(np.cross(points[2]-points[0],points[3]-points[1]))
        lengths=np.linalg.norm(spans,axis=1)
        for j in free:
            step=min(lengths[j]*.05,lengths.min()*.12,.001*scale*factor)
            for axis in [normal,unit(np.cross(normal,spans[j]))]:
                for alpha in (-1.,-.4,-.15,.15,.4,1.):
                    mids=np.array(s.mids,float)
                    mids[j]+=axis*step*alpha
                    t=replace(s,mids=mids)
                    try:
                        surface=checked(t)
                        dims=[surface.width,surface.height]
                        m=sample(t,factor)
                        if m.volume<0:m.invert()
                        if not m.is_volume or orientation(m,dims):continue
                    except (ValueError,AssertionError):continue
                    hit=field(m,engine(m),corner_normals(m,dims),grid[ix],dirs[ix],scale)
                    take=(hit[:,:,3]>base[:,:,3])|~np.isfinite(base[:,:,3])
                    pred=np.where(take[:,:,None],hit,base)
                    new=cost(ref[ix],pred,n[ix],x[ix],r[ix])
                    result=trial_gain(prev,new)
                    if result is not None:
                        v,count=result
                        out.append((t,dict(part=k,edge=j,gain=90*v,closed=count,type='normal',
                                           targets=np.unique(ix%len(rows)).tolist(),method='bands')))
    return out
