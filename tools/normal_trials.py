# Besiege LowPoly | Copyright (c) 2026 xsd
"""Measure local normal jumps on fixed rays across the seam, not the two midplanes."""
import numpy as np
import trimesh as tr
from dataclasses import replace
from hybridfit.ray import engine
from hybridfit.codec import sample,checked
from shared_edges import network
from shading import unit,boundary_samples,corner_normals
from flowlines import orientation



def rays(rows):
    p,n,x=[np.array([v[k] for v in rows],float) for k in ('point','normal','across')]
    radius=np.array([v['radius'] for v in rows])
    grid=p[:,None,:]+(x*radius[:,None])[:,None]*np.array([-.52,-.24,-.09,.09,.24,.52])[None,:,None]
    return grid,n,radius


def field(m,tree,normals,grid,n,size):
    # Vectorized first hits with a different viewing direction on each profile.
    v=np.repeat(n,grid.shape[1],axis=0)
    p=grid.reshape(-1,3)
    a,ix,f=tree.intersects_location(p+v*size,-v,multiple_hits=False)
    out=np.full((len(p),4),np.nan)
    if len(ix):
        w=tr.triangles.points_to_barycentric(m.triangles[f],a)
        ns=unit((normals[f]*w[:,:,None]).sum(1))
        ns[(v[ix]*ns).sum(1)<0]*=-1
        out[ix,:3]=ns
        out[ix,3]=((a-p[ix])*v[ix]).sum(1)
    return out.reshape(*grid.shape[:-1],4)


def turn(v):
    return np.degrees(np.arccos(np.clip((v[:,:-1,:3]*v[:,1:,:3]).sum(2),-1,1))).max(1)


def compare(ref,d,radius):
    a,b=turn(ref),turn(d)
    good=np.isfinite(a)&(np.max(abs(ref[:,:,3]),axis=1)<radius*3)&(a<9)
    paired=good & np.isfinite(b)&(np.max(abs(d[:,:,3]),axis=1)<radius)
    excess=np.where(paired,np.maximum(0,b-a),np.where(good,180.,0.))
    return good,paired,excess


def measure(source,geo,records,rows):
    grid,n,r=rays(rows)
    size=1.5*source.scale
    ref=field(source,engine(source),source.vertex_normals[source.faces],grid,n,size)
    full=tr.util.concatenate(list(geo.values()))
    orig=field(full,engine(full),boundary_samples(geo,records)[0],grid,n,size)
    return grid,n,r,ref,orig


def propose(specs,geo,records,source,rows,eligible,factor):
    if not rows:return []
    scale=1.5*source.scale
    grid,n,r,ref,orig=measure(source,geo,records,rows)
    valid,seen,excess=compare(ref,orig,r)
    fixed={(k,j)for e in network(specs) for k,j in e}
    names={k for i,row in enumerate(rows) if seen[i] and excess[i]>9 for k in row['parts']}
    result=[]
    for k in sorted(names&set(eligible)):
        s=specs[k]
        if len(s.nodes)!=4 or s.mask:continue
        ix=np.array([i for i,row in enumerate(rows) if valid[i] and k in row['parts']])
        active=seen[ix]
        if not active.any():continue
        base=orig[ix]
        near=[g for key,g in geo.items() if key!=k and
              (g.bounds[1]>=geo[k].bounds[0]-.08*scale).all() and
              (g.bounds[0]<=geo[k].bounds[1]+.08*scale).all()]
        if not near:continue
        group={a:v for a,v in geo.items() if id(v) in {id(m)for m in near}}
        m=tr.util.concatenate(near)
        background=field(m,engine(m),boundary_samples(group,records)[0],grid[ix],n[ix],scale)
        across=np.asarray([rows[i]['across'] for i in ix])
        old_error,old_dark=stripe_error(ref[ix],base,n[ix],across)
        target=unit(n[ix][active].mean(0))
        if np.linalg.norm(target)<.9:continue
        p=np.array(s.nodes)
        width=np.linalg.norm(np.roll(p,-1,0)-p,axis=1)
        for j in range(4):
            if (k,j) in fixed:continue
            step=min(width[j]*.035,width.min()*.08,scale*.0007*factor)
            for alpha in (-1.,-.45,.45,1.):
                mid=np.array(s.mids,dtype=float)
                mid[j]+=target*alpha*step
                t=replace(s,mids=mid)
                try:
                    surface=checked(t)
                    dims=[surface.width,surface.height]
                    if dims!=list(records[k]['grid']):continue
                    trial=sample(t,factor)
                    if trial.volume<0:trial.invert()
                    if not trial.is_volume or orientation(trial,dims):continue
                except (ValueError,AssertionError):continue
                hit=field(trial,engine(trial),corner_normals(trial,dims),grid[ix],n[ix],scale)
                take=(hit[:,:,3]>background[:,:,3])|~np.isfinite(background[:,:,3])
                d=np.where(take[:,:,None],hit,background)
                _,paired,cost=compare(ref[ix],d,r[ix])
                if (active&~paired).any():continue
                change=excess[ix]-cost
                if change.min() < -2 or change.max()<5:continue
                residual=(abs(d[active,:,3]-ref[ix][active,:,3])-abs(base[active,:,3]-ref[ix][active,:,3]))
                if np.any(residual>.25*r[ix][active,None]):continue
                error,dark=stripe_error(ref[ix],d,n[ix],across)
                if (error[active]>old_error[active]+1.e-5).any() or (dark[active]>old_dark[active]+1.e-5).any():continue
                score=change[active].sum()
                if score>5:
                    result.append((t,dict(part=k,edge=j,targets=ix[change>3].tolist(),gain=float(score),
                                          closed=int(((cost<=9)&(excess[ix]>9)).sum()),type='normal')))
    return result


def stripe_error(a,b,n,x):
    # Two grazing directions and the face-on light. A wider dark band has
    # a larger integral even if both transitions now have a smaller peak.
    lights=unit(n[:,None,:]+x[:,None,:]*np.array([-1.4,0.,1.4])[None,:,None])
    def diffuse(v):
        return np.maximum(0,np.einsum('njk,nlk->njl',v[:,:,:3],lights))
    diff=diffuse(a)-diffuse(b)
    return np.abs(diff).mean(1).max(1),np.maximum(diff,0.).mean(1).max(1)


def stripe_replay(source,old_geo,old_rec,new_geo,new_rec,rows):
    if not rows:return dict(tested=0,regressed=[],unverified=[],profiles=[])
    p,n,x=[np.asarray([r[k] for r in rows])for k in ('point','normal','across')]
    radius=np.array([r['radius'] for r in rows])
    grid=p[:,None,:]+np.linspace(-1,1,65)[None,:,None]*radius[:,None,None]*x[:,None,:]
    size=source.scale*1.5
    a=field(source,engine(source),source.vertex_normals[source.faces],grid,n,size)
    def read(geo,rec):
        m=tr.util.concatenate(list(geo.values()))
        return field(m,engine(m),boundary_samples(geo,rec)[0],grid,n,size)
    old,new=read(old_geo,old_rec),read(new_geo,new_rec)
    result=dict(tested=len(rows),regressed=[],unverified=[],profiles=[])
    def supported(v):
        return np.isfinite(v).all((1,2)) & (np.abs(v[:,:,3]).max(1)<3*radius)
    ok=supported(a)&supported(old)&supported(new)
    e,u=stripe_error(a,old,n,x)
    f,v=stripe_error(a,new,n,x)
    for i,row in enumerate(rows):
        if not ok[i]:
            result['unverified'].append(i)
            continue
        # Ignore float noise only. Never use this tolerance for contour comparisons.
        if f[i]>e[i]+1.e-5 or v[i]>u[i]+1.e-5:result['regressed'].append(i)
        result['profiles'].append(dict(index=i,parts=row['parts'],before=e[i],after=f[i],
                                       dark_before=u[i],dark_after=v[i]))
    return result
