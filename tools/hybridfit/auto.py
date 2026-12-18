# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Classify a connected measured part. No vehicle type, part name, or world-up assumptions."""
import numpy as np, trimesh as tr
from scipy.spatial import ConvexHull
from . import primitive
from .codec import controls,prism,Spec,sample,checked
from .band import band
from .ray import engine,cast

def simple(m):
    if not m.is_volume:return
    if len(m.faces)>5000 and m.face_adjacency_angles.max()<np.radians(30):return
    # Use extreme points of the convex hull so triangulated planar faces cost one part.
    if abs(m.convex_hull.volume-m.volume)>m.volume*1.e-5:return
    v=np.asarray(m.convex_hull.vertices)
    if len(v) in (6,8):
        from itertools import combinations
        for ids in combinations(range(len(v)),len(v)//2):
            a=v[list(ids)];b=np.delete(v,ids,axis=0)
            delta=b.mean(0)-a.mean(0)
            if np.linalg.norm((a+delta)[:,None]-b,axis=2).min(1).max()>m.scale*1e-6:continue
            normal=np.cross(a[1]-a[0],a[2]-a[0])
            if np.linalg.norm(normal)<1e-10:continue
            n=primitive.unit(normal)
            if np.ptp(a@n)>m.scale*1e-6:continue
            a=a[ConvexHull(a@primitive.basis(n).T).vertices]
            sp=prism(a,delta)
            if abs(sample(sp).volume/m.volume-1)<1e-4:return sp,'prism'+str(len(a))
    caps=sorted(m.facets,key=len,reverse=True)
    if len(caps)<2 or len(caps[1])<10:return
    a,b=[m.face_normals[c[0]] for c in caps[:2]]
    if a@b>-.99999:return
    ends=m.vertices@a
    if np.minimum(abs(ends-ends.min()),abs(ends-ends.max())).max()>m.scale*1.e-5:return
    corners=[]
    for c in caps[:2]:
        p=m.vertices[np.unique(m.faces[c])]
        x=p[ConvexHull(p@primitive.basis(a).T).vertices]
        ctr=x.mean(0);r=np.linalg.norm(x-ctr,axis=1)
        if np.ptp(r)>r.mean()*.002:return
        corners.append((ctr,r.mean()))
    (x,r),(y,s)=corners
    if abs(r-s)>.0001*r or abs(primitive.unit(x-y)@a)<.99999 or r*.29289<.011:return
    return controls(*primitive.cylinder(x,y,r)),'circle'

def chart(m,tolerance,steps=6):
    # Require a single rectangular height chart. No interpolating across holes.
    if m.euler_number!=1 or m.body_count!=1:raise ValueError('chart hole or multiple islands')
    if len(m.face_adjacency_angles) and m.face_adjacency_angles.max()>np.radians(33):raise ValueError('locked crease in chart')
    oriented=(m.area_faces[:,None]*m.face_normals).sum(0)
    n=primitive.unit(oriented)
    if (m.face_normals@n).min()<.18:raise ValueError('folded chart')
    basis=primitive.basis(n)
    from shapely import MultiPoint
    rect=np.array(MultiPoint(m.vertices@basis.T).minimum_rotated_rectangle.exterior.coords)[:4]@basis
    x,y=rect[1]-rect[0],rect[3]-rect[0]
    if np.cross(x,y)@n<0:x,y=y,x
    if abs(np.linalg.norm(np.cross(x,y))-np.linalg.norm(oriented))>1e-5*m.area:raise ValueError('cutout or oblique boundary')
    base=rect[0]+n*((m.vertices@n).max()+m.scale)
    view=engine(m)
    def points(a,b):
        start=base+np.clip(a,1.e-5,1-1.e-5)[...,None]*x+np.clip(b,1.e-5,1-1.e-5)[...,None]*y
        return cast(view,start,np.tile(-n,(len(start),1)))
    def evaluate(flip):
        k=np.linspace(0,1,2*steps+1)
        a,b=np.meshgrid(k,[0.,.5,1.])
        pts=points(*(q.ravel() for q in ((b,a) if flip else (a,b)))).reshape(3,-1,3)
        if not np.isfinite(pts).all():raise ValueError('missing chart samples')
        z=np.linspace(.013,.987,15)
        u,v=np.meshgrid(z,z)
        cost={0:(0,0,[])}
        half=.01
        for start in range(steps):
            if start not in cost:continue
            for end in range(start+1,steps+1):
                if end in cost and cost[end][0]<cost[start][0]+1:continue
                lo,hi=2*start,2*end
                q=pts[[0,0,2,2],[lo,hi,hi,lo]]
                linear=(q+np.roll(q,-1,axis=0))/2
                mids=pts[[0,1,2,1],[start+end,hi,start+end,lo]]
                loc=((start+u.ravel()*(end-start))/steps,v.ravel())
                truth=points(*loc[::-1] if flip else loc)
                if not np.isfinite(truth).all():raise ValueError('missed sample')
                for ctrl in [linear,mids]:
                    sp=Spec(q,ctrl,pos=q[0],scale=(half/10,)*3,thickness=10.)
                    surf=checked(sp)
                    # Score actual piecewise linear mid-grid independently of fit rays.
                    p,_=surf.grid();p=surf.machine(p)
                    ru=u.ravel()*surf.width;rv=v.ravel()*surf.height
                    i,j=ru.astype(int),rv.astype(int);s=(ru-i)[:,None];r=(rv-j)[:,None]
                    A,B,C,D=p[j,i],p[j,i+1],p[j+1,i],p[j+1,i+1]
                    out=np.where(s+r<=1,A+s*(B-A)+r*(C-A),D+(1-s)*(C-D)+(1-r)*(B-D))
                    error=np.linalg.norm(out-truth,axis=1)
                    if error.max()+half>tolerance:continue
                    tag='coons' if not surf.straight else ('flat' if abs(np.linalg.det(q[1:]-q[0]))<1e-7 else 'bilinear')
                    num,loss,path=cost[start]
                    new=(num+1,loss+error.max(),path+[(sp,tag)])
                    if end not in cost or new[:2]<cost[end][:2]:cost[end]=new
                    break
        return cost.get(steps)
    valid=[i for i in (evaluate(False),evaluate(True)) if i]
    for num,loss,path in sorted(valid,key=lambda v:v[:2]):
        worst=0
        for (a,_),(b,_) in zip(path,path[1:]):
            sa,sb=checked(a),checked(b)
            if sa.height!=sb.height:worst=np.inf;break
            def end(s,j):
                p,n=s.grid()
                return s.machine(p+s.h*n)[:,j]
            worst=max(worst,np.linalg.norm(end(sa,-1)-end(sb,0),axis=1).max())
        if worst>.005:continue
        return path,dict(strips=num,seam_max=float(worst),tolerance=tolerance)
    raise ValueError('unresolved height chart')

def classify(mesh,relative=.028,limit=150):
    """Input in game units. Reject unsupported surfaces rather than filling a hole."""
    mesh=mesh.copy()
    mesh.merge_vertices()
    s=simple(mesh)
    if s:return [s],dict(method=s[1])
    if not mesh.is_volume:
        return chart(mesh,relative*mesh.extents.max())
    if mesh.euler_number==0:
        raise ValueError('ring requires explicit non-track classification')
    from .smooth import fit
    return fit(mesh,relative*mesh.extents.min(),min(limit,16))

def choose(mesh,relative=.028,limit=150):
    groups=[];info=[]
    m=mesh.copy();m.merge_vertices()
    for component in m.split(only_watertight=False,repair=False):
        if component.is_watertight and component.volume<0:component.invert()
        if not component.is_watertight and np.any(component.face_adjacency_angles>np.radians(33)):
            # Only split actual open sheets. Do not unwrap a solid into unrelated faces.
            keep=component.face_adjacency[component.face_adjacency_angles<=np.radians(33)]
            parts=component.split(adjacency=keep,only_watertight=False,repair=False)
        else:parts=[component]
        for region in parts:
            out,stats=classify(region,relative,limit-len(groups))
            if not out or len(groups)+len(out)>limit:raise ValueError('budget cannot preserve all features')
            groups.extend(out);info.append(dict(first=len(groups)-len(out),count=len(out),kinds=[k for _,k in out],detail=stats))
    if not groups:raise ValueError('empty mesh')
    return groups,info
