"""Joint inverse fit of ten quads against the original triangle mesh."""
from experiment import *
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import torch as t
from views import inspect_seams

t.set_default_dtype(t.float64)
t.set_num_threads(1)
limits=threadpool_limits(limits=1)
outdir=HERE/'ten'
outdir.mkdir(exist_ok=True)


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


def path(q,edges):
    a,b=q[edges].unbind(1)
    m=q[12:]
    r,s=a-m,b-m
    x,y=unit(-s),unit(r)
    c=(x*y).sum(-1,keepdim=True).clamp(min=2**-.5)
    quat=unit(t.cat([t.linalg.cross(x,y),1+c],dim=1))
    h,w=quat[:,:3],quat[:,3:]
    def rotate(h,p):
        return p+2*t.linalg.cross(h,t.linalg.cross(h,p)+w*p)
    return t.stack([a+rotate(h,r),a,m,b,b+rotate(-h,s)],dim=1)


def spline(tau):
    t0=2*tau
    j=(t0>=1).astype(int)
    z=t0-j
    weights=np.stack([-z**3+2*z*z-z,3*z**3-5*z*z+2,-3*z**3+4*z*z+z,z**3-z*z],axis=1)*.5
    result=np.zeros((len(z),5))
    result[np.arange(len(z))[:,None],j[:,None]+np.arange(4)]=weights
    return result


def basis(faces,ids,dims):
    # Dense linear Coons evaluation in terms of the 20 five-point paths.
    params=[]
    ij=[]
    for f,(w,h) in enumerate(dims):
        k=len(params)
        grid=np.arange(k,k+(w+1)*(h+1)).reshape(h+1,w+1)
        for v in range(h+1):
            for u in range(w+1):
                params.append((f,u/w,v/h))
        for j in range(h):
            for i in range(w):
                a,b,c,d=grid[j:j+2,i:i+2].flat
                ij.extend(((a,b,c),(b,d,c)))
    f,u,v=np.array(params).T
    f=f.astype(int)
    def matrix(u,v):
        mat=np.zeros((len(f),112))
        for i,(p,r,s) in enumerate([(u,1-v,1-u),(v,u,1-v),(1-u,v,u),(1-v,1-u,v)]):
            idx=ids[f,i]
            p=np.where(faces[f,i]<faces[f,(i+1)%4],p,1-p)
            mat[np.arange(len(f))[:,None],12+5*idx[:,None]+np.arange(5)]=spline(p)*r[:,None]
        mat[np.arange(len(f))[:,None],faces[f]]=-np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],axis=1)
        return mat
    a=matrix(u,v)
    corner=((u==0)|(u==1))&((v==0)|(v==1))
    u=np.where(u==1,.94,np.where((u==0)&corner,.06,u))
    v=np.where(v==1,.94,np.where((v==0)&corner,.06,v))
    ref=matrix(u,v)
    return t.tensor(np.vstack([a,matrix(u+.05,v)-ref,matrix(u,v+.05)-ref])),np.array(ij)


def specs(q,faces,ids):
    return panels((q[faces],q[ids+12]),1.)


def sizes(q,edges,ids):
    lengths=np.linalg.norm(q[edges]-q[12:,None],axis=2).sum(1)
    return np.maximum(lengths[ids[:,:2]],lengths[ids[:,2:]])


def dims_of(q,edges,ids):
    return np.clip(np.ceil(sizes(q,edges,ids)*1.5),5,11).astype(int)


class Reference:
    def __init__(self,m):
        self.mesh=m
        self.center=t.tensor(m.bounds.mean(0))
        self.verts=t.tensor(np.array(m.vertices))
        self.norms=t.tensor(np.array(m.vertex_normals))
        self.kd=cKDTree(self.verts.numpy())
        self.score=audit(m)

    def distances(self,p):
        near=self.kd.query(p.detach().numpy())[1]
        n=self.norms[near]
        return ((p-self.verts[near])*n).sum(-1),n


def solve(ref,base,faces,edges,ids,start=None,dims=None,steps=105,weight=0,reg=.00075,normal=.016,tail=0.,
          quadrature=False,support=None,smooth=0):
    target=dims is not None
    if not target:
        dims=np.full((10,2),8,int)
    mat,tri=basis(faces,ids,dims)
    tri=t.as_tensor(tri)
    base=t.tensor(base)
    edges=t.as_tensor(edges)
    low=t.tensor(np.where(dims==5,0,(dims-1)/1.5+.008))
    high=t.tensor(np.where(dims==11,30,dims/1.5-.008))
    def objective(x):
        q=t.tensor(x.reshape(-1,3),requires_grad=True)
        paths=path(q,edges)
        points,du,dv=(mat @ t.cat([q[:12],paths.reshape(-1,3)])).chunk(3)
        outer=points+H*unit(t.linalg.cross(du,dv))
        a,b,c=outer[tri].unbind(1)
        cross=t.linalg.cross(b-a,c-a)
        center=(a+b+c)/3
        if quadrature:
            samples=t.cat([outer,center,(4*a+b+c)/6,(4*b+c+a)/6,(4*c+a+b)/6])
        else:
            samples=t.cat([outer,center,(b+c)*.5,(a+b)*.5,(a+c)*.5])
        d,n=ref.distances(samples)
        d2=d.square()
        nt=n[len(outer):len(outer)+len(tri)]
        if quadrature:
            area=t.linalg.vector_norm(cross.detach(),dim=1).clamp(min=.04)
            nrm=unit(center.detach()-ref.center)
            projection=(nrm*nt).sum(1).abs().clamp(min=.6)
            area=area/area.mean()
            metric=d2[len(outer):].reshape(4,-1)/projection.square()
            val=(metric*area).mean()+.12*d2[:len(outer)].mean()
            val+=normal*((unit(cross)-nt).square().sum(1)*area).mean()
            val+=tail*((metric.square()*area).mean()+.12*d2[:len(outer)].square().mean()).sqrt()
            val+=.0008*((area*t.linalg.vector_norm(cross,dim=1))**2).mean()
        else:
            val=d2.mean()+normal*(unit(cross)-nt).square().sum(1).mean()
            if tail:
                val=val+tail*d2.square().mean().sqrt()
        if support is not None:
            dirs,heights,strength=support
            extrema=(outer @ dirs.T).amax(0)
            deviations=(extrema-heights).square()
            val=val+strength*(deviations.mean()+.28*deviations[:6].mean())
        if smooth:
            nd=(unit(cross)-nt).square().sum(1)
            val+=smooth*(.5*nd.mean()+nd.square().mean().sqrt())
            val+=.2*t.relu(.10-(cross*nt).sum(1)).square().mean()
        val=val+reg*(q-base).square().sum(1).mean()
        # Protect the chart from folds and avoid collapsing its small triangles.
        val=val+2*t.relu(.032-(cross*nt).sum(1)).square().mean()
        lengths=t.linalg.vector_norm(q[edges]-q[12:,None],dim=2).sum(1)
        if weight:
            span=t.maximum(lengths[ids[:,:2]],lengths[ids[:,2:]])
            val=val+weight*(t.relu(low-span).square()+t.relu(span-high).square()).mean()
        val=val*1000
        val.backward()
        return float(val.detach()),q.grad.numpy().ravel()
    res=minimize(objective,(base.numpy() if start is None else start).ravel(),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=steps,ftol=1e-11,maxcor=20))
    return res.x.reshape(-1,3)


def evaluate(ref,q,faces,edges,ids,tag):
    s=specs(q,faces,ids)
    score=ref.score(assemble(s))
    seams=inspect_seams(s)
    print(tag, 'scores',np.round([score[k] for k in ('mean','p95','maximum')],5),score['miss'],
          'seams',seams['over_001'],round(seams['max_gap'],6),
          'dims',dims_of(q,edges,ids).tolist(),flush=True)
    np.savez(outdir/(tag+'.npz'),q=q,faces=faces,edges=edges,ids=ids)
    return score


if __name__=='__main__':
    ref=Reference(demo())
    for axis,angle in [(2,0),(2,45),(2,20),(2,-20),(0,0),(1,0)]:
        base,f,e,i=init(ref.mesh,axis,angle)
        q=solve(ref,base,f,e,i,steps=85)
        tag=f'a{axis}_{angle}'
        evaluate(ref,q,f,e,i,tag)
        print(sizes(q,e,i).round(2).tolist(),flush=True)
