"""Local fairing for connected 3/4-sided car skins in millimetres, before export."""
import numpy as np
from coach import edge

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)


def handles(a,m,b):
    r,s=a-m,b-m
    x,y=-unit(s),unit(r)
    v=np.cross(x,y)
    w=1+np.maximum((x*y).sum(-1,keepdims=True),np.sqrt(.5))
    scale=1/np.sqrt((v*v).sum(-1,keepdims=True)+w*w)
    v,w=v*scale,w*scale
    def rotate(p,v):
        return p+2*np.cross(v,np.cross(v,p)+w*p)
    return np.stack([a+rotate(r,v),a,m,b,b+rotate(s,-v)],-2)


def spline(t):
    t=np.asarray(t)
    k=np.minimum((2*t).astype(int),1)
    u=t*2-k
    c=np.stack([-u*(u-1)**2,3*u**3-5*u*u+2,-3*u**3+4*u*u+u,(u-1)*u*u],-1)*.5
    return np.where(k[...,None]==0,np.pad(c,((0,0),(0,1))),np.pad(c,((0,0),(1,0))))


def stencil(tri, guard=False):
    # A 5 by 5 preview stencil. Final scoring always reads the actual tessellation.
    u,v=np.meshgrid(np.linspace(0,1,6),np.linspace(0,1,6))
    orig_u,orig_v=u.ravel().copy(),v.ravel().copy()
    u[:,-1]-=.06
    v[-1,:]-=.06
    if tri:v[0,:]=.06
    else:u[[0,-1],0]=.06;v[0,[0,-1]]=.06
    u=u.ravel()
    v=v.ravel()
    def weights(u,v):
        if tri:
            vec=[(1-u,v),(v,u),(u,1-v)]
            corners=[v*0,v*(1-u),v*u]
        else:
            vec=[(1-v,u),(u,v),(v,1-u),(1-u,1-v)]
            corners=[(1-u)*(1-v),u*(1-v),u*v,(1-u)*v]
        return np.concatenate([k[:,None]*spline(t) for k,t in vec]+[-np.stack(corners,1)],1)
    W=weights(u,v)
    grads=np.vstack([weights(u+.05,v)-W,weights(u,v+.05)-W])
    if guard and not tri:
        points=weights(orig_u,orig_v)
        corners=np.array([0,5,35,30])
        prev=points[[6,4,29,31]]-points[corners]
        nxt=points[[1,11,34,24]]-points[corners]
        return np.vstack([grads,prev,nxt])
    return grads


def normals(verts,controls,W,penalties=None):
    h=handles(verts,controls,np.roll(verts,-1,axis=-2))
    path=np.concatenate([h.reshape(*verts.shape[:-2],-1,3),verts],-2)
    d=W@path
    n=unit(np.cross(d[...,36:72,:],d[...,:36,:]))
    if len(W)>72 and penalties is not None:
        # A corner folded against its neighbours may still have smooth sampled normals.
        face=np.cross(unit(d[...,72:76,:]),unit(d[...,76:80,:]))
        alignment=(face*n[...,[0,5,35,30],:]).sum(-1)
        penalties.append(np.minimum(alignment-.23,0.))
    return n.reshape(*verts.shape[:-2],6,6,3)


def refine(car,tags,knots,*,allow=None,protect=(),steps=10,limit=19,reg=.34,curve=.15,locked=(),bend=.0,guard=0.,weights=None,shoulder_angles=None):
    """Adjust selected right-side rails, reflect across X. Protect source styling folds.
    tags include only coupled panels. knots are shared corner positions allowed to move.
    allow and locked are optional sets of edges. protect lists panel pairs with a true crease.
    shoulder_angles maps protected (upper,lower) pairs to a signed outward cross-slope
    change in degrees, either constant or [front,rear]. The ridge itself stays fixed
    unless its end points are explicitly included in knots.
    """
    pv=[car.parts[t][2] for t in tags]
    rows=[[edge(a,b) for a,b in zip(v,np.roll(v,-1,axis=0))] for v in pv]
    locked=set(locked)
    excluded={frozenset(pair) for pair in protect}
    folds=[]
    for (upper,lower),degrees in (shoulder_angles or {}).items():
        i,j=tags.index(upper),tags.index(lower)
        shared=set(rows[i])&set(rows[j])
        target=np.broadcast_to(np.asarray(degrees,float),(2,))
        if (i==j or len(shared)!=1 or not np.isfinite(target).all() or np.max(abs(target))>=90):
            raise ValueError('Use adjacent shoulder panels and angles strictly within +/-90 degrees')
        e=shared.pop()
        k,h=rows[i].index(e),rows[j].index(e)
        if pv[i][k,2]>pv[i][(k+1)%len(pv[i]),2]:target=target[::-1]
        folds.append((i,k,j,h,not np.allclose(pv[i][k],pv[j][h]),np.radians(np.linspace(*target,6))))
        excluded.add(frozenset((upper,lower)))
    links=[]
    importance={frozenset(k):v for k,v in (weights or {}).items()}
    for i,q in enumerate(rows):
        for j in range(i):
            if frozenset([tags[i],tags[j]]) in excluded:continue
            for k,e in enumerate(q):
                if e in rows[j] and (allow is None or e in allow) and e not in locked:
                    h=rows[j].index(e)
                    links.append((i,k,j,h,not np.allclose(pv[i][k],pv[j][h])))
    if not links and not folds:raise ValueError('No shared edges in the selected faces')
    free=list(dict.fromkeys(rows[i][k] for i,k,*_ in links if min(p[0] for p in rows[i][k])>0))
    free=[e for e in free if np.linalg.norm(np.subtract(*list(e)))>60]
    start=[tuple(np.round(p,5)) for p in knots]
    nvar=len(start)+len(free)
    if nvar==0:raise ValueError('No free controls')
    sym=np.array([-1.,1.,1.])
    def key(p):return tuple(np.round(p,5))
    def index(p):
        for a,m in [(key(p),np.ones(3)),(key(p*sym),sym)]:
            if a in start:return start.index(a),m
        return nvar,np.ones(3)
    def shift(e):
        for k,m in [(e,np.ones(3)),(edge(*(np.array(list(e))*sym)),sym)]:
            if k in free:return len(start)+free.index(k),m
        return nvar,np.ones(3)
    def offset(e):
        midpoint=np.mean(list(e),axis=0)
        bow=car.curves.get(e,midpoint)-midpoint
        return bow if np.linalg.norm(bow)*car.scale>=10 else bow*0
    plan=[]
    for count in [3,4]:
        ids=[i for i,v in enumerate(pv) if len(v)==count]
        if not ids:continue
        P=np.stack([pv[i] for i in ids])
        E=[e for i in ids for e in rows[i]]
        def matrices(pairs):
            a,b=zip(*pairs)
            return np.reshape(a,P.shape[:2]),np.reshape(b,P.shape)
        dx,ds=matrices(index(p) for p in P.reshape(-1,3))
        mx,ms=matrices(shift(e) for e in E)
        off=np.array([offset(e) for e in E]).reshape(P.shape)
        plan.append((ids,P,dx,ds,mx,ms,off,stencil(count==3,guard>0)))
    def residual(values):
        n=len(values)
        X=np.pad(values.reshape(n,-1,3),((0,0),(0,1),(0,0)))
        bands={}
        errs=[]
        for ids,P,dx,ds,mx,ms,off,W in plan:
            V=P+X[:,dx]*ds
            C=(V+np.roll(V,-1,axis=2))*.5+off+X[:,mx]*ms
            penalties=[]
            H=normals(V,C,W,penalties)
            for p in penalties:errs.append(guard*p.reshape(n,-1))
            for axis in [2,3]:
                # Penalize reversals of curvature inside each panel.
                if bend:errs.append(bend*np.diff(H,axis=axis).reshape(n,-1))
                errs.append(curve*np.diff(H,n=2,axis=axis).reshape(n,-1))
            for t,i in enumerate(ids):
                h=H[:,t]
                bands[i]=([h[:,0],h[:,:,-1],h[:,-1,::-1],h[:,::-1,0]]
                        if P.shape[1]==4 else [h[:,:,0],h[:,-1],h[:,::-1,-1]])
        for i,k,j,h,rev,target in folds:
            a,b=bands[i][k],bands[j][h]
            if rev:b=b[:,::-1]
            # Compare projected slopes modulo pi so flipped windings agree.
            delta=np.arctan2(b[...,0],b[...,1])-np.arctan2(a[...,0],a[...,1])
            error=(delta-target+np.pi/2)%np.pi-np.pi/2
            wt=importance.get(frozenset((tags[i],tags[j])),1.)
            errs.append(wt*error*[.50,1,1,1,1,.50])
        for i,k,j,h,rev in links:
            a,b=bands[i][k],bands[j][h]
            if rev:b=b[:,::-1]
            sign=np.where((a*b).sum((1,2),keepdims=True)<0,-1.,1.)
            wt=importance.get(frozenset((tags[i],tags[j])),1.)
            errs.append((wt*(a-b*sign)*np.array([.50,1,1,1,1,.50])[None,:,None]).reshape(n,-1))
        return np.degrees(np.hstack(errs))
    x=np.zeros(3*nvar)
    for _ in range(steps):
        test=np.vstack([x,x+np.eye(len(x))*.12])
        y=np.vstack([residual(chunk) for chunk in np.array_split(test,max(1,len(test)//14))])
        r=y[0];J=(y[1:]-r)/.12
        step=np.linalg.solve(J@J.T+np.eye(len(x))*(reg**2+.02),-J@r-reg**2*x)
        opts=(x+np.array([0,.12,.3,.6,1])[:,None]*step).clip(-limit,limit)
        loss=np.linalg.norm(np.hstack([residual(opts),reg*opts]),axis=1)
        x=opts[loss.argmin()]
        if loss[0]-loss.min()<.001:break
    X=np.vstack([x.reshape(-1,3),np.zeros(3)])
    def moved(p):
        j,m=index(p)
        return p+X[j]*m
    changes={}
    for t,(g,c,v,m) in car.parts.items():
        V=np.stack([moved(p) for p in v])
        for a,b,p,q in zip(v,np.roll(v,-1,axis=0),V,np.roll(V,-1,axis=0)):
            e=edge(a,b)
            j,mul=shift(e)
            if e not in car.curves and j==nvar:continue
            if j==nvar:
                changes[edge(p,q)]=car.curves[e]+((p-a)+(q-b))*.5
            else:
                changes[edge(p,q)]=(p+q)*.5+offset(e)+X[j]*mul
        car.parts[t]=(g,c,V,m)
    car.curves=changes
    return dict(max_adjustment=float(abs(x).max()),shared=len(links))
