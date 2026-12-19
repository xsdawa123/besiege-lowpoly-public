"""Replay the shell fit. Does not modify model files."""
import numpy as np, trimesh as tr
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import seed.shell as s
from arcfit import join,patch,dot,length

B = [[0,1.524,-.702],[.509,1.524,-.622],[.933,1.524,-.38],
     [1.251,1.524,-.014],[1.423,1.524,.445],[1.356,1.524,1.064],
     [1.126,1.524,1.545],[.845,1.524,1.943],[.527,1.524,2.117]]
T = [[0,2.238,-.125],[.266,2.238,-.072],[.477,2.238,.055],
     [.647,2.238,.221],[.664,2.238,.437],[.503,2.235,.599],
     [.357,2.219,.783],[.349,2.159,1.417],[.368,2.063,2.044]]
M = [[0,1.925,-.447],[.79,1.904,-.125],[1.155,1.851,.431],
     [.877,1.871,1.29],[.502,1.761,2.191]]

def refit():
    raw=np.load("work/input/mesh.npz")
    f=raw["f"];v=raw["v"]
    tri=v[f[np.load("work/inventory/faces.npz")["patch"]==13254]]
    g=tr.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)
    samples,ids=tr.sample.sample_surface(g,330000,seed=41)
    norm=g.face_normals[ids]
    mask=(samples[:,0]>=-.02)&(norm[:,1]>-.1)
    samples,norm=samples[mask],norm[mask];tree=cKDTree(samples)

    pr=np.vstack((B,T,M))
    sd=np.ones_like(pr)*.046; sd[:9,1]=.002;sd[9:18,1]=.014;sd[9:18,[0,2]]=.025
    sd[[0,9,18],0]=0;sd[[8,17,22]]=.012;sd[8,1]=.0005
    sd[15:17,0]=.014
    order=np.zeros(4,int)
    def make(x):
        x=x.reshape(-1,len(pr),3)
        a=pr+x*sd
        q=np.stack([a[:,[i,i+2,i+11,i+9,i+1,i//2+19,i+10,i//2+18]] for i in range(0,8,2)],axis=1)
        return q,patch(q,np.full((len(x),4),s.HALF),6)
    x0=np.zeros(pr.size)
    for j in range(5):
        q,p=make(x0)
        distance,id=tree.query(p[0]); hit=samples[id]; ori=norm[id]; fac=np.maximum(.19,np.minimum(1.,.036/(distance+.001)))
        print("sample residual", j,np.quantile(distance,[.5,.9,.99,1]))
        def objective(x):
            q,p=make(x)
            e,o,step,z,di,n=join(p,order)
            proj=dot(p-hit,ori)*fac
            ey=p[:,:,-1,:,1];ez=p[:,:,-1,:,2];ex=p[:,:,-1,:,0]
            top=2.268-.008*np.maximum(ez-.30,0)-.07*np.maximum(ez-.63,0)-.055*np.maximum(ez-.95,0)
            sag=length(q[:,:,4:]-.5*(q[:,:,:4]+np.roll(q[:,:,:4],-1,2)))
            vert=length(q[:,:,[0,1]]-q[:,:,[7,5]])+length(q[:,:,[3,2]]-q[:,:,[7,5]])
            terms=[np.maximum(vert-1.289,0)/.001,np.minimum(sag-.011,0)/.0006,x.reshape(len(p),-1)*.64,proj/.011,(p-hit)*fac[...,None]/.047,
                    e/(.036 if j<2 else .017),di/.20,
                    (p[:,:,0,:,1]-1.531)/.005,
                    np.maximum(ey-top,0)/.004,
                    np.maximum(ex-.369,0)*(ez>.74)/.008,
                    np.minimum(ey-top+.021,0)/.011]
            return np.column_stack([t.reshape(len(p),-1) for t in terms])
        def jac(x):
            return ((objective(x+np.eye(len(x))*1e-5)-objective(x))/1e-5).T
        x0=least_squares(lambda x:objective(x)[0],x0,jac=jac,max_nfev=5,bounds=(-1.65,1.65)).x
    a=pr+sd*x0.reshape(pr.shape)
    return g,pr,a

def seat(a):
    # Mate to the asymmetric fixed lips, then tuck the base inside the floor.
    a=a.copy()
    a[:9,1]=1.538
    a[0,2]=-.717
    a[1,2]=-.641
    a[8,0]=.45
    a[-1,[0,2]]=[.437,2.242]
    return a.round(6)

def front(tri,x,y):
    # Largest Z over nondegenerate projected triangles for one front view ray.
    pt=np.array([x,y,0.])
    projected=tri.copy()
    projected[:,:,2]=0
    area=np.cross(projected[:,1]-projected[:,0],projected[:,2]-projected[:,0])[:,2]
    ok=abs(area)>1.e-12
    rel=projected[ok]-pt
    bary=np.cross(np.roll(rel,-1,axis=1),np.roll(rel,1,axis=1))[:,:,2]/area[ok,None]
    hit=(bary>=-1.e-8).all(1)
    return (bary[hit]*tri[ok][hit,:,2]).sum(1).max()

def report():
    from roof_fit import top_cover,overlap
    from relief import solid
    from seed.detail import build as fittings
    from trimesh.proximity import closest_point_naive
    source,initial,fit=refit()
    final=np.vstack([s.B,s.T,s.M])
    print("replay control deviation",abs(final-seat(fit)).max())
    geo,arc=s.examine()
    assert len(arc.pos)==4
    print("lower limit",min(geo[k].bounds[0,1] for k in arc.pos+arc.neg))
    for stage,a in [('initial',initial),('fit',fit),('seated',final)]:
        q=s.polygons(a[:9],a[9:18],a[18:])
        p=patch(q[None],np.full((1,4),s.HALF),6)[0].reshape(-1,3)
        dist=closest_point_naive(source,p)[1]
        print(stage,'outer grid vs. patch 13254 median/p95/max',np.quantile(dist,[.5,.95,1]))
    k,body,zone=top_cover(geo,arc)
    print("cover",k,overlap(geo[k],body,zone)[:,2].max())
    for side in ['p','n']:
        lip=geo['shell_cheek_'+side]
        sidewall=geo['shell_'+side+'3']
        print("lip overlap",side,tr.boolean.intersection([lip,sidewall],engine='manifold').volume)
    detail={k:solid(sp,s.F) for k,(sp,_) in fittings().items()}
    raw=np.load("work/input/mesh.npz")
    groups=np.load("work/inventory/faces.npz")["group"]
    original=raw["v"][raw["f"][np.isin(groups,[61,62,66])]]
    merged=np.vstack([m.triangles for m in [*geo.values(),*detail.values()]])
    for x in [.35,.37,.40]:
        print('sight depth',x,front(original,x,1.796),front(merged,x,1.796))
    all_units=tr.boolean.union([*geo.values(),*detail.values()],engine='manifold')
    print("with fittings",len(geo)+len(detail),all_units.is_volume,all_units.body_count)
    assert all_units.is_volume and all_units.body_count==1

if __name__=='__main__':
    report()
