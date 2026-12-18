# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
# Generalized from the local curve_fit ten/seamfit/seam16 experiments.
import itertools
from collections import defaultdict
import numpy as np,trimesh as tr
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch as t
from .codec import Spec,checked,sample
from .ray import cast,engine
def rays(mesh,dirs,plane=False):
    d=dirs*mesh.extents
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    return mesh.bounds.mean(0)+d*np.linalg.norm(mesh.extents),-d

def project(mesh,origins,dirs):
    p=cast(engine(mesh),origins,dirs)
    if not np.isfinite(p).all():raise ValueError('open radial chart')
    return p
def init(mesh,axis=2,theta=0,cap=1.35):
    # Three four-point rings. The polar caps are quads, no collapsed tips.
    a=np.arange(4)*np.pi/2+np.pi/4
    pts=np.array([[np.cos(x),np.sin(x),z] for z in [-cap*.707,0,cap*.707] for x in a])
    faces=[[3,2,1,0],[8,9,10,11]]
    for i in range(2):
        for j in range(4):
            k=4*i+j
            h=4*i+(j+1)%4
            faces.append([k,h,h+4,k+4])
    edges,ids=np.unique(np.sort(np.stack([faces,np.roll(faces,-1,axis=1)],axis=-1).reshape(-1,2),axis=1),
                        axis=0,return_inverse=True)
    assert len(edges)==20
    dirs=np.vstack([pts,pts[edges].mean(axis=1)])
    dirs=dirs @ Rotation.from_euler('z',theta,degrees=True).as_matrix().T
    dirs=np.roll(dirs,axis-2,axis=1)
    base=project(mesh,*rays(mesh,dirs,False))
    return base,np.array(faces),edges,ids.reshape(-1,4)


def unit(x):
    return t.nn.functional.normalize(x,dim=-1)


def spline(tau):
    t0=2*tau
    j=(t0>=1).astype(int)
    z=t0-j
    weights=np.stack([-z**3+2*z*z-z,3*z**3-5*z*z+2,-3*z**3+4*z*z+z,z**3-z*z],axis=1)*.5
    result=np.zeros((len(z),5))
    result[np.arange(len(z))[:,None],j[:,None]+np.arange(4)]=weights
    return result


class Reference:
    def __init__(self,m):
        self.mesh=m
        self.center=t.tensor(m.bounds.mean(0))
        self.verts=t.tensor(np.array(m.vertices))
        self.norms=t.tensor(np.array(m.vertex_normals))
        self.kd=cKDTree(self.verts.numpy())
        self.support=supports(self)

    def distances(self,p):
        near=self.kd.query(p.detach().numpy())[1]
        n=self.norms[near]
        return ((p-self.verts[near])*n).sum(-1),n


def supports(ref):
    # Sample a mix of coordinate, axial silhouette and general directions.
    t0=np.arange(96)*np.pi/48
    circle=np.stack([np.cos(t0),np.sin(t0),np.zeros(len(t0))],axis=1)
    dirs=t.tensor(np.vstack([np.eye(3),-np.eye(3),circle[1:],np.roll(circle[1:],1,1),
                            np.roll(circle[1:],2,1),tr.creation.icosphere(subdivisions=1).vertices]))
    heights=t.stack([(chunk @ dirs.T).amax(0) for chunk in ref.verts.split(16384)]).amax(0)
    return dirs,heights


def coons(faces,edges,ids,dims):
    # Assemble the dense patch evaluation including the local finite difference
    # directions at each edge and corner used by Unity.
    nv=faces.max()+1
    params=[]
    ij=[]
    pairs=defaultdict(list)
    for f,(w,h) in enumerate(dims):
        k=len(params)
        grid=np.arange(k,k+(w+1)*(h+1)).reshape(h+1,w+1)
        for j,line in enumerate([grid[0],grid[:,-1],grid[-1,::-1],grid[::-1,0]]):
            pairs[ids[f,j]].append(line if faces[f,j]<faces[f,(j+1)%4] else line[::-1])
        for v in range(h+1):
            for u in range(w+1):params.append((f,u/w,v/h))
        for j in range(h):
            for i in range(w):
                a,b,c,d=grid[j:j+2,i:i+2].flat
                ij.extend(((a,b,c),(b,d,c)))
    f,u,v=np.array(params).T
    f=f.astype(int)
    def matrix(u,v):
        mat=np.zeros((len(f),nv+len(edges)*5))
        for i,(p,r) in enumerate([(u,1-v),(v,u),(1-u,v),(1-v,1-u)]):
            idx=ids[f,i]
            p=np.where(faces[f,i]<faces[f,(i+1)%4],p,1-p)
            mat[np.arange(len(f))[:,None],nv+5*idx[:,None]+np.arange(5)]=spline(p)*r[:,None]
        mat[np.arange(len(f))[:,None],faces[f]]=-np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],axis=1)
        return mat
    a=matrix(u,v)
    corner=((u==0)|(u==1))&((v==0)|(v==1))
    u=np.where(u==1,.94,np.where((u==0)&corner,.06,u))
    v=np.where(v==1,.94,np.where((v==0)&corner,.06,v))
    ref=matrix(u,v)
    if any(len(lines)!=2 or len(lines[0])!=len(lines[1]) for lines in pairs.values()):
        raise ValueError('shared edge sample counts differ')
    joins=np.concatenate([np.stack(lines,axis=1) for lines in pairs.values()])
    return t.tensor(np.vstack([a,matrix(u+.05,v)-ref,matrix(u,v+.05)-ref])),t.tensor(ij),t.tensor(joins)


def paths(q,edges,nv):
    a,b=q[edges].unbind(1)
    m=q[nv:]
    r,s=a-m,b-m
    x,y=unit(-s),unit(r)
    c=(x*y).sum(-1,keepdim=True).clamp(min=2**-.5)
    quat=unit(t.cat([t.linalg.cross(x,y),1+c],dim=1))
    h,w=quat[:,:3],quat[:,3:]
    def rotate(h,p):
        return p+2*t.linalg.cross(h,t.linalg.cross(h,p)+w*p)
    return t.stack([a+rotate(h,r),a,m,b,b+rotate(-h,s)],dim=1)


def normals(verts,tri):
    a,b,c=verts[tri].unbind(1)
    cross=t.linalg.cross(b-a,c-a)
    sums=t.zeros_like(verts)
    for j in range(3):
        sums.index_add_(0,tri[:,j],cross)
    return unit(sums),cross,(a+b+c)/3


def make(q,f,e,i,half):
    return [Spec(q[r],q[len(q)-len(e)+u],pos=tuple(q[r[0]]),scale=(half/10,)*3,thickness=10.)
            for r,u in zip(f,i)]


def run(ref,base,f,e,i,dims,half,start=None,reg=.0004,seam=.08,accuracy=1.,constraint=.4,steps=100,verbose=False,lighting=0.):
    nv=len(base)-len(e)
    low=t.tensor(np.where(dims==5,0,(dims-1)/1.5+.009))
    high=t.tensor(np.where(dims==11,30,dims/1.5-.009))
    mat,tri,join=coons(f,e,i,dims)
    base=t.tensor(base)
    edges=t.tensor(e)
    dirs,heights=ref.support
    def loss(x):
        q=t.tensor(x.reshape(-1,3),requires_grad=True)
        ctrl=t.cat([q[:nv],paths(q,edges,nv).reshape(-1,3)])
        pts,du,dv=(mat@ctrl).chunk(3)
        side=unit(t.linalg.cross(du,dv))
        outer=pts+half*side
        ns,cross,centers=normals(outer,tri)
        ns_delta=(ns[join[:,0]]-ns[join[:,1]]).square().sum(1)
        delta=(side[join[:,0]]-side[join[:,1]]).square().sum(1)
        near,nt=ref.distances(t.cat([outer,centers]))
        dn=1-(unit(cross)*nt[len(outer):]).sum(1)
        target=near.square()
        # Preserve silhouette and fit the exterior. Use vertex normals at the
        # sampled junctions, so coincident edges alone aren't scored as smooth.
        extent=((outer@dirs.T).amax(0)-heights).square()
        val=(.38*target[:len(outer)].mean()+target[len(outer):].mean()
            +.45*target.square().mean().sqrt()+.39*extent.mean()+.22*extent[:6].mean())*accuracy
        val+=.026*dn.mean()+.015*dn.square().mean().sqrt()
        val+=seam*(ns_delta.mean()+.60*ns_delta.square().mean().sqrt()+.015*delta.mean())
        if lighting:
            # Also keep highlights from pinching at the shared corners.
            vertex_err=(ns-nt[:len(outer)]).square().sum(1)
            val+=lighting*(vertex_err.mean()+.65*vertex_err.square().mean().sqrt())
            val+=seam*.45*ns_delta.pow(5).mean().pow(.2)
            val+=.006*t.relu(1.-lengths_of_edges(q,edges)).square().mean()
        val+=reg*(q-base).square().sum(1).mean()
        val+=2*t.relu(.058-(cross*nt[len(outer):]).sum(1)).square().mean()
        val+=1.4*t.relu(dn-.07).square().mean()
        lengths=t.linalg.vector_norm(q[edges]-q[nv:,None],dim=2).sum(1)
        span=t.maximum(lengths[i[:,:2]],lengths[i[:,2:]])
        val+=constraint*(t.relu(low-span).square()+t.relu(span-high).square()).mean()
        val+=3*t.relu(.025-(q[nv:]-q[edges].mean(1)).norm(dim=1)).square().mean()
        val=val*1000
        val.backward()
        return float(val.detach()),q.grad.numpy().ravel()
    res=minimize(loss,(base.numpy() if start is None else start).ravel(),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=steps,ftol=1e-12,maxcor=24))
    if verbose:print(res.fun,res.nit,res.message)
    return res.x.reshape(-1,3)

def lengths_of_edges(q,edges):
    return t.linalg.vector_norm(q[edges[:,0]]-q[edges[:,1]],dim=1)


def cube(ref,deg=0,ratios=(1,1,1.18),parity=0,split=(2,1,2)):
    # Two by one by two cuboid. Each pair of neighbouring charts reuses a boundary.
    dims=np.array(split)
    faces=[]
    keys=[]
    for k,sign in itertools.product(range(3),[-1,1]):
        u=(k+1)%3
        v=(k+2)%3
        for i,j in itertools.product(range(dims[u]),range(dims[v])):
            p=np.zeros((4,3))
            p[:,k]=sign
            p[:,u]=np.linspace(-1,1,dims[u]+1)[[i,i+1,i+1,i]]
            p[:,v]=np.linspace(-1,1,dims[v]+1)[[j,j,j+1,j+1]]
            p=p[::sign]
            a,b=u,v
            if (i+j+k+(sign==1)+parity)%2:
                p=np.roll(p,1,0)
                a,b=v,u
            faces.append(p)
            keys.append([a,b])
    vtx,f=np.unique(np.array(faces).reshape(-1,3),axis=0,return_inverse=True)
    f=f.reshape(-1,4)
    e,ids=np.unique(np.sort(np.stack([f,np.roll(f,-1,axis=1)],axis=-1).reshape(-1,2),axis=1),axis=0,return_inverse=True)
    ids=ids.reshape(-1,4)
    dirs=np.vstack([vtx,vtx[e].mean(1)])*ratios
    dirs=dirs@Rotation.from_euler('z',deg,degrees=True).as_matrix().T
    base=project(ref.mesh,*rays(ref.mesh,dirs,False))

    return (base,f,e,ids),np.array(keys)


def assess(ref,q,f,e,i,half):
    specs=make(q,f,e,i,half)
    ss=[checked(s) for s in specs]
    if any(any(a.straight for a in s.edges) for s in ss):raise ValueError('edge snapped straight')
    dims=np.array([(s.width,s.height) for s in ss])
    _,tri,j=coons(f,e,i,dims)
    vv=t.tensor(np.concatenate([s.mesh()[0][(s.width+1)*(s.height+1):] for s in ss]),dtype=t.float64)
    ns,cross,c=normals(vv,tri)
    gap=(vv[j[:,0]]-vv[j[:,1]]).norm(dim=1)
    deg=t.rad2deg(t.acos((ns[j[:,0]]*ns[j[:,1]]).sum(1).clamp(-1,1)))
    center=ref.mesh.bounds.mean(0)
    if (((c-t.tensor(center))*cross).sum(1)<=0).any():raise ValueError('folded surface')
    # Compare outer intersections, not the nearest side of a hollow shell.
    result=tr.util.concatenate([sample(s) for s in specs])
    dirs=tr.creation.icosphere(subdivisions=5).vertices
    o,d=rays(ref.mesh,dirs)
    err=np.linalg.norm(cast(engine(ref.mesh),o,d)-cast(engine(result),o,d),axis=1)
    if not np.isfinite(err).all():raise ValueError('open seam')
    return specs,dict(count=len(f),seam_max=float(gap.max()),angle_max=float(deg.max()),
                       p95=float(np.quantile(err,.95)),peak=float(err.max()),rays=len(err),miss=0)

def fit_impl(m,tol,limit):
    if not m.is_volume or m.euler_number!=2 or not m.is_convex and m.volume/m.convex_hull.volume<.965:
        raise ValueError('non-convex or non-solid')
    if len(m.faces)<90 or m.face_adjacency_angles.max()>np.radians(33):raise ValueError('protected crease')
    if any(m.area_faces[patch].sum()>.04*m.area and np.ptp(m.face_normals[patch],axis=0).max()<.001 for patch in m.facets):raise ValueError('protected flat')
    ref=Reference(m)
    half=.01
    scale=max(m.extents)/10
    trials=[]
    for count in [6,10,16]:
        if count>limit:break
        if count==10:
            design=init(m,axis=int(m.extents.argmax()))
            keys=np.zeros((10,2),int);keys[2:,1]=1
        else:
            axes=np.argsort(m.extents)
            dims=np.ones(3,int)
            if count==16:dims[axes[1:]]=2
            design,keys=cube(ref,ratios=(1,1,1),split=dims)
        base,f,e,i=design
        try:
            q=run(ref,*design,np.full((count,2),6),half,steps=65,constraint=0,seam=.01,accuracy=1/scale**2)
            lengths=np.linalg.norm(q[e]-q[len(base)-len(e):,None],axis=2).sum(1)
            span=np.maximum(lengths[i[:,:2]],lengths[i[:,2:]])
            dims=np.zeros_like(keys)
            for k in np.unique(keys):dims[keys==k]=round(np.median(np.clip(np.ceil(1.5*span[keys==k]),5,11)))
            if count==10:
                # Both polar caps must agree with the waist. Avoid conflicting
                # choices due to the max of opposing edge lengths.
                dims[:]=int(np.median(dims))
            for strength in [1.,45.,500.]:
                q=run(ref,*design,dims,half,q,seam=.25,steps=100,reg=.0002,accuracy=1/scale**2,constraint=strength,lighting=.01)
                actual=np.array([[checked(s).width,checked(s).height] for s in make(q,f,e,i,half)])
                if np.array_equal(actual,dims):break
            specs,info=assess(ref,q,f,e,i,half)
            trials.append(info)
            if info['peak']<=tol*2.4 and info['p95']<=tol and info['angle_max']<=18 and info['seam_max']<=.005:
                return [(s,'coons') for s in specs],dict(options=trials)
        except (ValueError,FloatingPointError) as ex:
            trials.append(dict(count=count,reject=str(ex)))
    raise ValueError('shell checks failed '+str(trials))

def fit(m,tol,limit=16):
    threads=t.get_num_threads()
    try:
        t.set_num_threads(1)
        with t.enable_grad():
            old=t.get_default_dtype()
            try:
                t.set_default_dtype(t.float64)
                return fit_impl(m,tol,limit)
            finally:t.set_default_dtype(old)
    finally:t.set_num_threads(threads)
