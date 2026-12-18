from ten import *
from outline10 import supports
from seam_probe import dest
from collections import defaultdict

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


def data(tag):
    p=(outdir if (outdir/(tag+'.npz')).is_file() else dest)/(tag+'.npz')
    d=np.load(p)
    return tuple(d[k] for k in ('q','faces','edges','ids'))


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


def check(ref,q,f,e,i,half,tag=None):
    sp=make(q,f,e,i,half)
    dims=np.array([[Surface(s).width,Surface(s).height] for s in sp])
    try:mat,tri,j=coons(f,e,i,dims)
    except ValueError:
        print('Unequal grid',tag,dims.tolist(),flush=True)
        return
    verts=t.tensor(np.concatenate([Surface(s).mesh()[0][(w+1)*(h+1):] for s,(w,h) in zip(sp,dims)]),dtype=t.float64)
    n,cross,centers=normals(verts,tri)
    err=t.rad2deg(t.acos((n[j[:,0]]*n[j[:,1]]).sum(1).clamp(-1,1))).numpy()
    gap=(verts[j[:,0]]-verts[j[:,1]]).norm(dim=1).numpy()
    _,nt=ref.distances(centers)
    normerr=t.rad2deg(t.acos((unit(cross)*nt).sum(1).clamp(-1,1))).numpy()
    model=assemble(sp)
    audit=ref.score(model)
    print(tag,'normal',np.percentile(err,[0,50,95,100]).round(3),'gap',round(gap.max(),6),'facet',round(normerr.max().item(),2),
         'fit',np.round(list(audit.values())[1:],5),'size',model.extents.round(3),flush=True)
    if tag is not None:
        np.savez(dest/(tag+'.npz'),q=q,faces=f,edges=e,ids=i,half=half)


def optimize(ref,design,dims,half,seam,tag,steps=110,accuracy=1,reg=.0004,initial=None):
    base,f,e,i=design
    q=initial
    for strength in [.16,1.4,15,130]:
        q=run(ref,base,f,e,i,dims,half,q,seam=seam,steps=steps,accuracy=accuracy,constraint=strength,reg=reg)
        sp=make(q,f,e,i,half)
        if strength>=1 and np.array_equal(dims,[[Surface(s).width,Surface(s).height] for s in sp]):break
    check(ref,q,f,e,i,half,tag)
    return q


def reference():
    ref=Reference(demo())
    dirs,heights=supports(ref)
    ref.support=dirs[:291],heights[:291]
    return ref


if __name__=='__main__':
    ref=reference()
    design=data('refinefair')
    check(ref,*design,.025)
    for seam in [.07,.3,1.2]:
        optimize(ref,design,np.full((10,2),7),.002,seam,'s10_'+str(seam))
