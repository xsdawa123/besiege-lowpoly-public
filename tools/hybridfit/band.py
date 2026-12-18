# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Recover a through-opening and minimize patch count on its two boundaries."""
import numpy as np, shapely as sh, trimesh as tr
from .codec import controls,checked,Surface,unit,Spec
from .surface import Edge

def polygon(t,grid):
    polys=sh.polygons(t)
    return sh.union_all(polys[sh.area(polys)>grid*grid],grid_size=grid)
def loops(g):
    if not isinstance(g,sh.Polygon) or not g.is_valid:raise ValueError('not one connected outline')
    holes=sorted((sh.Polygon(h) for h in g.interiors),key=lambda x:-x.area)
    if not holes or holes[0].area<.12*g.area or any(x.area>.0003*g.area for x in holes[1:]):
        raise ValueError('opening count')
    return sh.Polygon(g.exterior),holes[0]
def dist(a,b):
    return float(sh.hausdorff_distance(a,b,densify=.2))
def angle(a,b):
    return np.rad2deg(np.arccos(np.clip(unit(a)@unit(b),-1,1)))

def options(target,tol,factor):
    p=target[0];q=target[-1]
    line=sh.LineString(target)
    mid=(p+q)*.5
    chord=sh.LineString([p,q])
    err=dist(chord,line)
    if err<=tol:return [(mid,err,True)]
    if line.length>np.linalg.norm(q-p)*1.73:return []
    best=None
    for frac in [.5,.45,.55]:
        ctrl=np.array(line.interpolate(frac,normalized=True).coords[0])
        for amp in [1.,1.08,.94,1.17]:
            m=mid+(ctrl-mid)*amp
            if np.linalg.norm(m-mid)*factor<.012:continue
            e=Edge(np.r_[p,0]*factor,np.r_[m,0]*factor,np.r_[q,0]*factor)
            for div in [int(np.clip(np.ceil(e.length*1.5),5,11))]:
                approx=e.raw(np.linspace(0,1,div+1))[:,:2]/factor
                er=dist(sh.LineString(approx),line)
                if best is None or er<best[1]:best=(m,er,False)
    return [best] if best and best[1]<=tol*1.1 else []

def band(src,template,axis,span,factor,relative):
    # Local coordinates from actual extrusion, independent of world orientation or names.
    u=unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
    plane=np.stack((u,np.cross(axis,u)))
    origin=axis*sum(span)*.5
    grid=np.linalg.norm(np.ptp(src.reshape(-1,3),axis=0))*1e-5
    outer,inner=loops(polygon(src@plane.T,grid))
    h=min(sh.minimum_rotated_rectangle(outer).exterior.length/2,np.ptp(np.array(outer.exterior.coords),axis=0).min())
    h=min(np.linalg.norm(np.diff(np.array(sh.oriented_envelope(outer).exterior.coords),axis=0),axis=1))
    tol=relative*h
    if template is not None:
        a,b=loops(polygon(template@plane.T,grid))
        if max(dist(a.exterior,outer.exterior),dist(b.exterior,inner.exterior))>h*.16:raise ValueError('projection mismatch')
        width=2*(a.area-b.area)/(a.length+b.length)
    else:
        width=2*(outer.area-inner.area)/(outer.length+inner.length)
    if not tol*1.4<width<h*.31:raise ValueError('not a thin band')
    simple=sh.simplify(outer,min(tol*.25,h*.006)).exterior
    p=np.asarray(simple.coords)[:-1]
    if len(p)>65 or len(p)<4:raise ValueError('complex outline')
    k=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1).argmax()
    p=np.roll(p,-k,axis=0)
    # Make the two sides of every join identical. Keep sharp corners mandatory.
    e=np.roll(p,-1,axis=0)-p
    e=e/np.linalg.norm(e,axis=1)[:,None]
    n=np.column_stack([-e[:,1],e[:,0]])*(1 if simple.is_ccw else -1)
    v=p+width*(n+np.roll(n,1,axis=0))/(1+(n*np.roll(n,1,axis=0)).sum(1,keepdims=True))
    N=len(p)
    if not sh.Polygon(v).is_valid:raise ValueError('offset intersects')
    turn=np.array([angle(e[i-1],e[i]) for i in range(N)])
    hard=turn>39
    p=np.vstack([p,p[0]]);v=np.vstack([v,v[0]])
    def world(x):return (x@plane+origin)*factor
    def candidate(i,j):
        A,B=p[i:j+1],v[i:j+1]
        opts=options(A,tol*.86,factor)
        if not opts:return
        other=options(B,tol,factor)
        if not other:return
        a,_,sa=opts[0];b,_,sb=other[0]
        q=world(np.array([A[0],A[-1],B[-1],B[0]]))
        m=world(np.array([a,(A[-1]+B[-1])/2,b,(A[0]+B[0])/2]))
        sp=controls(q,axis*(span[1]-span[0])*factor*.5,m)
        surface=checked(sp)
        mid,norm=surface.grid()
        if (norm@norm[0,0]).min()<.99:return
        proj=surface.machine(mid)@plane.T/factor
        left,right=proj[0],proj[-1]
        if not sh.Polygon(np.vstack([left,right[::-1]])).is_valid:return
        miss=max(dist(sh.LineString(x),sh.LineString(y)) for x,y in [(left,A),(right,B)])
        if miss>tol:return
        if min(np.linalg.norm(left-right,axis=1))<width*.65:return
        return dict(i=i,j=j,sp=sp,curve=not(sa and sb),err=miss,edge=left,inside=right)
    paths={0:(0,0.,[])}
    for i in range(N):
        if i not in paths:continue
        for j in range(i+1,N+1):
            if hard[i+1:j].any() or sum(turn[i+1:j])>170:break
            c=candidate(i,j)
            if c is None:continue
            num,cost,best=paths[i]
            s=(num+1,cost+(c['err']/tol)**2+.06*c['curve'],best+[c])
            if j not in paths or s[:2]<paths[j][:2]:paths[j]=s
    best=paths[N][2]
    a,b=[sh.Polygon(np.vstack([c[n][:-1] for c in best])) for n in ('edge','inside')]
    if not a.is_valid or not b.is_valid or not a.contains(b):raise ValueError('hole lost')
    err=dist(a.exterior,outer.exterior)
    if err>tol*1.21:raise ValueError('exterior residual')
    old=None
    if template is not None:
        s,t=loops(polygon(template@plane.T,grid))
        old=dist(s.exterior,outer.exterior)
        if err>old+tol*.1 or dist(b.exterior,inner.exterior)>dist(t.exterior,inner.exterior)+tol*.5:raise ValueError('worse outline')
    return [(z['sp'],'coons' if z['curve'] else 'prism4') for z in best],dict(max_outer=err,previous_outer=old,tolerance=tol,locked=int(hard.sum()),hole_ratio=b.area/inner.area,intervals=[[z['i'],z['j']] for z in best])
