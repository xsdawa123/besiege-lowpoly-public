"""Fit a longitudinal top cover to the input and verify triangular intersections."""
import numpy as np
import trimesh as tr
from hybridfit.ray import cast,engine
from hybridfit.codec import Spec,checked
from relief import solid
from shapely.geometry import Polygon, box
from scipy.optimize import minimize
from scipy.interpolate import interp1d
def height(mesh,x,z):
    x,z=np.broadcast_arrays(x,z)
    o=np.c_[x.ravel(),np.full(x.size,mesh.bounds[1,1]+mesh.scale),z.ravel()]
    return cast(engine(mesh),o,np.tile([0.,-1.,0.],(len(o),1)))[:,1].reshape(x.shape)

def planes(mesh):
    for q in mesh.triangles:
        n=np.cross(q[1]-q[0],q[2]-q[0])
        if n[1]<1e-11:continue
        yield Polygon(q[:,[0,2]]),np.array([-n[0],-n[2],n@q[0]])/n[1]

def overlap(plate,shell,zone):
    top=list(planes(plate));result=[]
    for a,p in planes(shell):
        a=a.intersection(zone)
        if not a.area:continue
        for b,q in top:
            x=a.intersection(b)
            if x.area<=1.e-12:continue
            v=np.array(x.exterior.coords)
            result.extend(np.c_[v,np.c_[v,np.ones(len(v))]@(p-q)])
    if not result:raise ValueError('disjoint cover')
    return np.array(result)

def z0safe(m,shell):return m.bounds[0,2]<shell.bounds[1,2] and m.bounds[1,2]>shell.bounds[0,2]
def top_cover(geometry,arc):
    shell=tr.util.concatenate([geometry[k] for k in arc.pos+arc.neg])
    mid=arc.mid;level=shell.bounds[1,1]
    options=[]
    for k,m in geometry.items():
        x,y,z=m.extents
        if not (m.bounds[0,0]<mid<m.bounds[1,0] and z>x and x>.25*z and z0safe(m,shell) and y<.4*z and
                abs(m.bounds[1,1]-level)<.15*arc.size and z>.5*arc.size):continue
        options.append((x*z,k))
    if not options:raise ValueError('no centered cover')
    k=max(options)[1];plate=geometry[k]
    (x0,_,z0),(x1,_,z1)=plate.bounds;L=z1-z0
    # Bound the front by the start of the separate lip, excluding the gun aperture.
    lip=[m.bounds[0,2] for name,m in geometry.items() if name!=k and
        m.bounds[0,0]<mid<m.bounds[1,0] and z0+L*.6<m.bounds[0,2]<z1 and m.bounds[1,2]>z1 and
        m.bounds[1,1]>plate.bounds[0,1] and m.extents[0]>.55*plate.extents[0]]
    end=min(lip,default=z1)
    return k,shell,box(x0-.1*L,z0+.05*L,x1+.1*L,end)

def inspect(geo,arc,reference):
    k,shell,zone=top_cover(geo,arc)
    plate=geo[k];x0,z0,x1,z1=zone.bounds
    gaps=overlap(plate,shell,zone)
    L=plate.extents[2];step=L/700
    x=np.arange(x0,x1,step)+step*.31;z=np.arange(z0,z1,step)[:,None]+step*.31
    a=height(plate,x,z);b=height(shell,x,z)
    limits=sorted([k,*arc.pos,*arc.neg])
    above=[m for n,m in geo.items() if n not in limits and m.bounds[1,1]>plate.bounds[0,1] and
           m.bounds[1,2]>z0 and m.bounds[0,2]<z1 and m.bounds[0,0]<x1 and m.bounds[1,0]>x0]
    cover=height(tr.util.concatenate(above),x,z) if above else np.full(a.shape,np.nan)
    visible=(b>a)&(~np.isfinite(cover)|(b>cover))
    width=plate.extents[0]*.37
    xx=np.linspace(arc.mid-width,arc.mid+width,121)
    zz=np.linspace(z0+.055*L,z1,160)[:,None]
    err=abs(height(plate,xx,zz)-height(reference,xx,zz))
    return dict(plate=k,zone=zone.bounds,max_penetration=float(gaps[:,2].max()),exposed=int(visible.sum()),
                median=float(np.nanmedian(err)),p95=float(np.nanpercentile(err,95)),valid=int(np.isfinite(err).sum()))

def fit_cover(geo,arc,reference):
    k,shell,zone=top_cover(geo,arc);old=geo[k]
    mid=arc.mid;L=old.extents[2];f=arc.f
    low,high=old.bounds[:,2]
    z=np.linspace(*zone.bounds[1::2],89)
    x=np.linspace(mid-.32*old.extents[0],mid+.32*old.extents[0],41)
    y=np.nanmedian(height(reference,x,z[:,None]),axis=1)
    # Robust quadratic fit, excluding hatches and bolts.
    ok=np.isfinite(y)
    for _ in range(4):
        fit=np.polyfit(z[ok],y[ok],2)
        ok&=abs(y-np.polyval(fit,z))<.009*L
    depths=np.array([low,(low+high)/2,high])
    target=np.polyval(fit,depths)
    half=(old.extents[1]-abs(np.ptp(target)))/2
    half=np.clip(half,.027*L,.05*L)
    coords=old.vertices
    widths=np.array([np.max(abs(coords[abs(coords[:,2]-i)<L*.08,0]-mid)) for i in [low,high]])
    b=np.interp(depths,[low,high],widths)
    def make(h,pad):
        slope=np.gradient(h,depths)
        dy=half/np.sqrt(1+slope*slope)
        q=np.c_[mid+b+pad,h-dy,depths+slope*dy]
        verts=q[[0,0,2,2]].copy();verts[[1,2],0]=2*mid-verts[[1,2],0]
        mids=(verts+np.roll(verts,-1,0))/2;mids[[1,3]]=q[1];mids[1,0]=2*mid-mids[1,0]
        return Spec(verts*f,mids*f,pos=verts[0]*f,scale=[half*f/10]*3,thickness=10.)
    zone=box(zone.bounds[0],zone.bounds[1]-.01*L,zone.bounds[2],zone.bounds[3])
    trials=[]
    for pad in [0.,-.009*L,-.016*L,.008*L]:
        h=target.copy()
        for _ in range(6):
            spec=make(h,pad);m=solid(spec,f)
            delta=overlap(m,shell,zone)
            # Solve for the smallest correction compatible with every overlap vertex.
            xx=(delta[:,1]-low)/L
            W=np.c_[2*(xx-.5)*(xx-1),4*xx*(1-xx),2*xx*(xx-.5)]
            if delta[:,2].max()<-L*.00085:break
            change=delta[:,2]+L*.0016+W@(h-target)
            result=minimize(lambda v:v@v,np.full(3,.02*L),jac=lambda v:2*v,
                       constraints=dict(type='ineq',fun=lambda v:W@v-change,jac=lambda v:W),method='SLSQP',tol=1e-10)
            h=target+result.x
        if delta[:,2].max()>0 or abs(h-target).max()>.025*L:continue
        err=abs(height(m,mid,z)-y)
        trials.append((float(np.nanmedian(err)+.65*np.nanquantile(err,.95)+.13*abs(pad)),spec))
    if not trials:raise ValueError('roof cannot be seated')
    return k,min(trials,key=lambda t:t[0])[1]
