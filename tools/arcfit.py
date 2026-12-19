"""Symmetric curved panel strips. No scene-specific unit numbers, coordinates or filenames."""
from dataclasses import replace
import numpy as np, itertools
from scipy.optimize import least_squares
from hybridfit.codec import Spec,checked
from seams import unit,boundary
from hybridfit.surface import read_bsg

def length(v):return np.linalg.norm(v,axis=-1)
def dot(a,b):return (a*b).sum(-1)
flip=np.array([-1.,1.,1.])
def spin(a,j):return np.stack([np.rot90(g,k,axes=(1,2)) for g,k in zip(a.swapaxes(0,1),j)],1)
def cp(a,j):return np.stack([np.roll(g.reshape(-1,2,4,3),-k,axis=2).reshape(-1,8,3) for g,k in zip(a.swapaxes(0,1),j)],1)

def candidates(data,labels):
    out={}
    for key,item in data['records'].items():
        if item['kind']!='coons' or item['curved_edges']!=4 or len(item['spec']['nodes'])!=4:continue
        sp=Spec(**item['spec'])
        if np.ptp(sp.scale)>1.e-6 or item['grid'][0]!=item['grid'][1]:continue
        raw=np.vstack([sp.nodes,sp.mids])/data['game_units_per_source']
        # Put the lowest transverse boundary first. Preserve original handedness.
        j=int(np.argmin((raw[:4,1]+np.roll(raw[:4,1],-1))*.5))
        normalized=cp(raw[None,None],[j])[0,0]
        out[key]=(normalized,(-j)%4,sp,labels[key]['layer'])
    return out

def discover(data,labels):
    import networkx as nx
    allc=candidates(data,labels)
    g=nx.Graph()
    for (a,(x,_,_,layer)),(b,(y,_,_,other)) in itertools.combinations(allc.items(),2):
        if layer!=other:continue
        for i,j in itertools.product(range(4),repeat=2):
            u=x[[i,i+4,(i+1)%4]];v=y[[j,j+4,(j+1)%4]]
            size=min(length(u[0]-u[2]),length(v[0]-v[2]))
            d=min(length(u-v).max(),length(u-v[::-1]).max())
            if d<.125*size:
                g.add_edge(a,b,edges={a:i,b:j},ratio=float(d/size))
    for keys in nx.connected_components(g):
        if len(keys)<4:continue
        sides=g.subgraph(keys)
        bands=nx.Graph()
        for a,b,row in sides.edges(data=True):
            if set(row['edges'].values()).issubset({1,3}):bands.add_edge(a,b)
        for chain in nx.connected_components(bands):
            chain=sorted(chain)
            centers={k:allc[k][0].mean(0) for k in chain}
            mid=float(np.round(np.mean(list(centers.values()),axis=0)[0],12))
            pos=[k for k,x in centers.items() if x[0]>mid]
            if len(pos)*2!=len(chain) or len(pos)<2:continue
            pos.sort(key=lambda k:centers[k][2])
            neg=[min(chain,key=lambda b:length(centers[b]-(centers[k]*flip+[2*mid,0,0]))) for k in pos]
            if len(set(neg+pos))!=len(chain):continue
            if not all(bands.has_edge(a,b) for a,b in zip(neg[::-1]+pos,neg[::-1][1:]+pos)):continue
            if any(sides[a][b]['edges'][a]!=1 for a,b in zip(pos,pos[1:])):continue
            q=np.stack([allc[k][0] for k in pos]);q[:,:,0]-=mid
            twin=np.stack([allc[k][0] for k in neg]);twin[:,:,0]-=mid
            if length(twin-q*flip).max()>1.e-5:continue
            yield Arc(data,pos,neg,allc,mid,q,len(keys)>len(chain))

def edge(a,b,m,t):
    r=a-m;s=b-m;u=-unit(s);v=unit(r)
    w=np.cross(u,v);d=1+np.maximum(dot(u,v),np.sqrt(.5))
    h=np.sqrt(d*d+dot(w,w));w=w/h[...,None];d=(d/h)[...,None]
    def rot(y,j):return y+2*np.cross(j,np.cross(j,y)+d*y)
    path=np.stack([a+rot(r,w),a,m,b,b+rot(s,-w)],-2)
    k=np.minimum((2*t).astype(int),1)
    z=(2*t-k)[:,None]
    A,B,C,D=[path[...,k+j,:] for j in range(4)]
    return .5*(2*B+(C-A)*z+(2*A-5*B+4*C-D)*z*z+(-A+3*B-3*C+D)*z**3)

def patch(q,h,N):
    u,v=np.meshgrid(np.linspace(0,1,N),np.linspace(0,1,N))
    x,y=u.copy(),v.copy()
    x[:,-1]=.94;y[-1,:]=.94;x[[0,-1],0]=.06;y[0,[0,-1]]=.06
    U=np.stack([u,x,x+.05,x]).ravel();V=np.stack([v,y,y,y+.05]).ravel()
    # Only evaluate the few distinct parameters needed on each boundary.
    def sample(i,t):
        a,b=np.unique(t,return_inverse=True)
        return edge(q[:,:,i],q[:,:,(i+1)%4],q[:,:,4+i],a)[:,:,b]
    lo,ri,hi,le=[sample(i,t) for i,t in enumerate([U,V,1-U,1-V])]
    U=U[:,None];V=V[:,None];a,b,c,d=[q[:,:,j,None,:] for j in range(4)]
    z=(1-V)*(lo-(1-U)*a-U*b)+V*(hi-(1-U)*d-U*c)+ri*U+le*(1-U)
    p,q0,qx,qy=np.split(z,4,axis=2)
    return (p+h[...,None,None]*unit(np.cross(qy-q0,qx-q0))).reshape(*p.shape[:2],N,N,3)

def normals(p):
    a,b,c,d=p[:,:,:-1,:-1],p[:,:,:-1,1:],p[:,:,1:,:-1],p[:,:,1:,1:]
    f=np.cross(c-a,b-a);g=np.cross(c-b,d-b)
    n=np.zeros_like(p)
    n[:,:,:-1,:-1]+=f;n[:,:,1:,1:]+=g;n[:,:,:-1,1:]+=f+g;n[:,:,1:,:-1]+=f+g
    return unit(n)

def adjacent(grid):
    right=grid[:,:,:,0];left=np.roll(grid[:,:,:,-1],1,axis=1)
    left[:,0]=right[:,0]*flip
    return left,right

def join(p,order):
    n=spin(normals(spin(p,order)),-order)
    a,b=adjacent(p);l,r=adjacent(n)
    dx,dy=adjacent(np.diff(p,axis=3));dx[:,0]*=-1
    dl,dr=adjacent(np.diff(n,axis=3));dl[:,0]*=-1
    v=unit(np.gradient(a+b,axis=2));cross=unit(np.cross(l+r,v))
    gap=a-b;over=dot(cross,gap)
    def move(d,t):return (over*.5/np.maximum(dot(cross,t),1.e-8))[...,None]*d
    diff=unit(l-move(dl,dx))-unit(r+move(dr,dy))
    va,vb=np.diff(a,axis=2),np.diff(b,axis=2)
    da,db=dx[:,:,1:].copy(),dy[:,:,:-1].copy()
    for j,k in enumerate(order):
        if k%2:
            db[:,j]=dy[:,j,1:]
            if j+1<len(order):da[:,j+1]=dx[:,j+1,:-1]
    da[:,0]=dx[:,0,1:] if order[0]%2 else dx[:,0,:-1]
    na,nb=unit(np.cross(va,da)),unit(np.cross(vb,db))
    steps=np.stack([dot(gap[:,:,:-1],nb),dot(gap[:,:,1:],nb),-dot(gap[:,:,:-1],na),-dot(gap[:,:,1:],na)],-1)
    return diff,over,steps,dot(v,gap),na-nb,n

def metrics(p,order):
    e,o,s,*_=join(p,order)
    angle=np.rad2deg(2*np.arcsin(np.clip(length(e)*.5,0,1)))
    a,b=adjacent(join(p,order)[-1]);raw=np.rad2deg(np.arccos(np.clip(dot(a,b),-1,1)))
    return dict(vertex_angle_max=float(raw.max()),vertex_mean=float(raw.mean()),angle_max=float(angle.max()),angle_mean=float(angle.mean()),step_max=float(s.max()),overlap_min=float(o.min()),edges=angle.max(axis=(0,2)).tolist())

class Arc:
    def __init__(self,data,pos,neg,allc,mid,q,stacked):
        self.pos,self.neg,self.mid,self.q,self.stacked=pos,neg,mid,q,stacked
        self.order=np.array([allc[k][1] for k in pos])
        self.f=data['game_units_per_source'];self.specs={k:allc[k][2] for k in pos+neg}
        self.N=checked(self.specs[pos[0]]).width+1
        self.t=np.array([self.specs[k].scale[0]*10/self.f for k in pos])
        self.size=np.median(length(q[:,1]-q[:,0]))
        self.data=data
        if any(checked(sp).width+1!=self.N for sp in self.specs.values()):raise ValueError('varying grids')
    def actual(self,specs=None,order=None):
        arr=[]
        for key,o in zip(self.pos,self.order if order is None else order):
            u=checked((specs or self.specs)[key]);p,n=u.grid()
            a=u.machine(p+n*u.h).astype(float)/self.f
            a[:,:,0]-=self.mid
            arr.append(np.rot90(a,-o))
        return np.array(arr)[None]
    def make(self,q,t,order):
        result={}
        for k,raw,h in zip(zip(self.pos,self.neg),cp(q[None],order)[0],t):
            for name,mirror in zip(k,[1,flip]):
                v=(raw*mirror+[self.mid,0,0])*self.f
                result[name]=replace(self.specs[name],nodes=v[:4],mids=v[4:],pos=v[0],scale=[h*self.f/10]*3)
                if checked(result[name]).width!=self.N-1 or checked(result[name]).height!=self.N-1:raise ValueError('grid change')
        return result
    def optimize(self,order,steps=30,weight=1.,roof=None,level=1.,source=None,anchor=1.,rim_weight=0.):
        q=self.q;t=self.t;L=self.size;N=self.N
        ref=self.actual();outward=join(ref,self.order)[-1]
        sd=np.ones_like(q)*L*.016
        sd[:,[0,1,4],1]=L*.003;sd[:,[2,3,6],1]=L*.005
        sd[-1,[1,2,5]]=L*.008
        sd[0,[0,3,7],0]=L*.006
        count=q.size+len(q)
        def face_cloud(p):
            if rim_weight:
                # Move the sample towards the start of each cell, especially the
                # first band which the centroid objective tends to miss.
                return .4*(p[:,:,:-1,:-1]+p[:,:,:-1,1:])+.1*(p[:,:,1:,1:]+p[:,:,1:,:-1])
            return (p[:,:,:-1,:-1]+p[:,:,1:,1:]+p[:,:,1:,:-1]+p[:,:,:-1,1:])*.25
        if source is not None:
            from hybridfit.ray import engine,cast
            anchors=face_cloud(ref)
            normals=unit(face_cloud(outward))
            ray=normals.reshape(-1,3)
            origin=anchors.reshape(-1,3)+[self.mid,0,0]+ray*L*.09
            hit=cast(engine(source),origin,-ray).reshape(anchors.shape)-[self.mid,0,0]
            active=np.isfinite(hit).all(-1)&(length(hit-anchors)<L*.07)
            desired=np.where(active[...,None],hit,anchors)
        def decode(x):
            x=x.reshape(-1,count)
            return q+x[:,:q.size].reshape(-1,*q.shape)*sd,t*(1+x[:,q.size:]*.16)
        def fun(x):
            a,h=decode(x)
            p=spin(patch(cp(a,order),h,N),-order)
            e,o,s,z,di,n=join(p,order)
            distance=dot(p-ref,outward)/L
            keys=a[:,:,[0,3]];nexts=np.roll(a[:,:,[1,2]],1,axis=1);nexts[:,0]=keys[:,0]*flip
            limit=np.minimum(length(keys-nexts)*self.f-.0065,0)
            nl,nr=adjacent(n)
            terms=[.6*x.reshape(-1,count),e/.0026*weight,(nl-nr)/.003*weight,limit/.00009,distance/.011,
                   np.maximum(abs(distance)-.012,0)/.002,(o/L-.003)/.0016,
                   np.minimum(o/L-.0019,0)/.00011,z/L/.0018,(s/L+.000008)/.00013,
                   np.maximum(s/L+.000002,0)*weight/.00004,di/.13,(p-ref)/L/.028,(n-outward)/.045]
            # A level footprint in the controls must not turn into scallops after extrusion.
            if source is not None:
                r=dot(face_cloud(p)-desired,normals)*active/(L*.012)
                # Cauchy-like influence limit: antennas/bolts must not pull the parent sheet.
                if rim_weight:terms.append(r[:,:,:1]*rim_weight)
                terms.append(r if anchor==1 else anchor*r/np.sqrt(1+(r/2.8)**2))
                if anchor!=1:
                    terms.extend([distance*anchor/.024, (p[:,:,0,:,1]-ref[:,:,0,:,1])*anchor/(.018*L)])
            if level and np.ptp(self.q[:,[0,1,4],1])<.022*L:
                lower=p[:,:,0,:,1];t=np.linspace(0.,1.,lower.shape[-1])
                sag=lower-((1-t)*lower[:,:,:1]+t*lower[:,:,-1:])
                terms.extend([level*sag/(L*.0025),level*np.diff(lower,axis=2)/(L*.004)])
            if roof is not None:
                start,end,x0,x1,coeff=roof
                edge=p[:,:,-1];z=edge[...,2]
                keep=(ref[:,:,-1,:,2]>start-.02*L)&(ref[:,:,-1,:,2]<end+.075*L)
                mask=np.where(keep,1.,0.)
                dh=(edge[...,1]-np.polyval(coeff,z))/L
                limit=x0+(x1-x0)*(z-start)/(end-start)
                dx=(edge[...,0]-limit)/L
                terms.extend([mask*np.maximum(dh+.003,0)/.00065,mask*np.minimum(dh+.025,0)/.004,
                              mask*np.maximum(dx+.004,0)/.0016])
            return np.column_stack([v.reshape(len(p),-1) for v in terms])
        def jac(x):
            eps=1.e-5
            return ((fun(x+eps*np.eye(count))-fun(x))/eps).T
        res=least_squares(lambda x:fun(x)[0],np.zeros(count),jac=jac,bounds=(-1.85,1.85),max_nfev=steps)
        a,h=decode(res.x)
        return self.make(a[0],h[0],order)

    def fit_datum(self, height, steps=50, tolerance=.00065):
        """Fit the extruded perimeter to a measured horizontal ledge, keeping the cap.
        Only for strips whose source has a verified level seat. Tolerance is relative
        to the panel span. Recheck both mirrors, joins and cap on the serialized mesh.
        """
        if not np.isfinite(height) or not 0 < tolerance < 1:
            raise ValueError('invalid ledge plane or tolerance')
        ref=self.actual()
        L=self.size
        base=self.q.copy()
        bottom=[0,1,4]
        order=self.order
        base[:,bottom,1]+=height-np.mean(ref[0,:,0,:,1],axis=1)[:,None]
        sd=np.full_like(base,.006*L)
        sd[:,bottom,1]=.016*L
        sd[:,[2,3,6]]=.0002*L
        def surface(x):
            q=base+x.reshape(-1,*base.shape)*sd
            return spin(patch(cp(q,order),np.broadcast_to(self.t,(len(q),len(order))),self.N),-order)
        def residual(x):
            g=surface(x)
            e,o,s,z,di,n=join(g,order)
            a,b=adjacent(n)
            u,v=adjacent(g)
            terms=[x.reshape(len(g),-1), (g[:,:,0,:,1]-height)/(L*tolerance),
                   (u[:,:,0,1]-v[:,:,0,1])/(L*.00019),
                   (g[:,:,-1]-ref[:,:,-1])/(L*.000032),
                   (g[...,::2]-ref[...,::2])/(L*.009),
                   e/.006,(a-b)/.006,np.maximum(length(a-b)-.022,0)/.0007,
                   (o-.002*L)/(.0015*L),np.minimum(o-.00075*L,0)/(.000065*L),
                   z/(.002*L),s/(.00008*L),np.maximum(s-.000094*L,0)/(.000007*L)]
            return np.column_stack([t.reshape(len(g),-1) for t in terms])
        def jac(x):
            return ((residual(x+1e-5*np.eye(x.size))-residual(x))/1e-5).T
        fit=least_squares(lambda x:residual(x)[0],np.zeros(base.size),jac=jac,
                          bounds=(-2.5,2.5),max_nfev=steps)
        return self.make(base+fit.x.reshape(base.shape)*sd,self.t,order)


def datum_gate(arc, datum, result):
    """Compare the whole lower boundary with a source-measured seat in source units."""
    if datum is None:
        return
    y, tol = float(datum['height']), float(datum['max_error'])
    if not np.isfinite([y,tol]).all() or tol <= 0:
        raise ValueError('invalid perimeter measurement')
    # discover() requires a mirror pair. Check real negative halves as well,
    # since serialization and grid orientation can differ.
    rows = []
    for keys in (arc.pos, arc.neg):
        for k,o in zip(keys,arc.order,strict=True):
            mesh = checked(arc.specs[k])
            p,n = mesh.grid()
            pair = [np.rot90(mesh.machine(p+sign*n*mesh.h).astype(float)/arc.f,-o)
                    for sign in (-1,1)]
            outer = max(pair,key=lambda q:abs(q[:,:,0]-arc.mid).mean())
            rows.extend(outer[0,:,1])
    report = dict(samples=len(rows), spread=float(np.ptp(rows)),
                  error=float(np.max(np.abs(np.asarray(rows)-y))))
    result['datum'] = report
    if not np.isfinite(report['error']) or report['error'] > tol:
        result['issues'].append('datum')
