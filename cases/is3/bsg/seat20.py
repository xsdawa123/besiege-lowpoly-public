from pathlib import Path
import json,sys,numpy as np,time
from scipy.optimize import least_squares
src=Path('optimize18.py').read_text(encoding='utf8')
exec(src[src.index('def norm'):src.index('def grid')])
recs=json.loads(Path("IS-3_R2_150/skins.json").read_text())["records"]
base=np.array([recs[f'part_{i:03}']['spec'][k] for i in [101,103,105,107] for k in ['nodes','mids']]).reshape(4,8,3)*400
sd=np.ones_like(base)*18
sd[:,0:2,1]=sd[:,4,1]=3
sd[:,2:4,1]=sd[:,6,1]=6
sd[3,[1,2,5],:]=4
sd[2:,2:4]=7
sd[0,[0,3,7],0]=8
def grids(x):
 xy=reorder(base+x.reshape(-1,100)[:,:96].reshape(-1,4,8,3)*sd)
 q=xy[:,:,:4]
 m=xy[:,:,4:]
src=src.replace('P+34*n','P+(34+x.reshape(-1,100)[:,96:,None,None]*6)*n')
exec('def grid(x):'+Path(__file__).read_text(encoding='utf8').split('def grids(x):')[1].split('src=src.replace')[0]+src[src.index(' u,v=np.meshgrid'):src.index('def fun')])
_grid=grid
def grid(x):return tuple(undo(z) for z in _grid(x))
def simple(p):
 a,b,c,d=p[:,:,:-1,:-1],p[:,:,:-1,1:],p[:,:,1:,:-1],p[:,:,1:,1:]
 f=np.cross(c-a,b-a);g=np.cross(c-b,d-b)
 vn=np.zeros_like(p)
 vn[:,:,:-1,:-1]+=f;vn[:,:,1:,1:]+=g;vn[:,:,:-1,1:]+=f+g;vn[:,:,1:,:-1]+=f+g
 return unit(vn)
cfg=list(map(int,sys.argv[1])) if __name__=='__main__' else [0]*4
def reorder(x):
 return np.stack([np.roll(x[:,i].reshape(-1,2,4,3),-k,axis=2).reshape(-1,8,3) for i,k in enumerate(cfg)],axis=1)
def rotation(p,sgn):return np.stack([np.rot90(p[:,i],k*sgn,(1,2)) for i,k in enumerate(cfg)],axis=1)
def undo(p):return rotation(p,-1)
def smooth(p):return undo(simple(rotation(p,1)))
def adj(y):
 l=y[:,:,:,-1][:,[0,0,1,2]].copy()
 l[:,0]=y[:,0,:,0]*[-1,1,1]
 return l,y[:,:,:,0]
def compare(p):
 n=smooth(p)
 a,b=adj(p);na,nb=adj(n)
 z=a-b
 v=unit(np.gradient(a+b,axis=2))
 A,B=adj(np.diff(p,axis=3));A[:,0]*=-1
 I,J=adj(np.diff(n,axis=3));I[:,0]*=-1
 T=unit(np.cross((na+nb),v))
 overlap=(T*z).sum(3)
 left=unit(na-I*(overlap[...,None]*.5/np.sum(A*T,axis=3,keepdims=True)))
 right=unit(nb+J*(overlap[...,None]*.5/np.sum(B*T,axis=3,keepdims=True)))
 # outside normals of the two triangles closest to each edge segment
 va=np.diff(a,axis=2);vb=np.diff(b,axis=2)
 AA=A[:,:,1:].copy();BB=B[:,:,:-1].copy()
 for j,rot in enumerate(cfg):
  if rot%2:
   BB[:,j]=B[:,j,1:]
   if j<3:AA[:,j+1]=A[:,j,:-1] if False else A[:,j+1,:-1]
 AA[:,0]=A[:,0,1:] if cfg[0]%2 else A[:,0,:-1]
 l=unit(np.cross(va,AA));r=unit(np.cross(vb,BB))
 # a must fall inside right plane, b inside left plane
 def dot(a,b):return (a*b).sum(3)
 u=np.stack([dot(z[:,:,:-1],r),dot(z[:,:,1:],r),dot(-z[:,:,:-1],l),dot(-z[:,:,1:],l)],-1)
 dva=unit(np.gradient(a,axis=2));dvb=unit(np.gradient(b,axis=2))
 projL=dot(z,v)-overlap*dot(A,v)/dot(A,T)
 projR=dot(z,v)-overlap*dot(B,v)/dot(B,T)
 left=unit(left-.5*projL[...,None]*np.gradient(na,axis=2)/norm(np.gradient(a,axis=2)))
 right=unit(right+.5*projR[...,None]*np.gradient(nb,axis=2)/norm(np.gradient(b,axis=2)))
 return left-right,overlap,u,dot(v,z),l-r
ref=grid(np.zeros(100))[0]
def show(x):
 p,n=grid(x)
 err,o,s,k,di=compare(p)
 print('angles',np.round(np.degrees(norm(err)[0,:,:,0]),2),'maxStep',round(s.max(),3),'p95',round(np.percentile(s,95),3),'overlap',o.min().round(3),o.max().round(3),'offset',norm(p-ref).max().round(2),'maxN',norm(smooth(p)-smooth(ref)).max().round(3),flush=True)
roof=np.load('section20.npy')
r3=np.load('lip1010.npy')
p3,n3=grid(r3)
def capfit(p):
 # Check the full two adjacent ridges. The outermost sliver at the back sits underneath the commander's hatch.
 edge=np.concatenate([p[:,2,5,1:],p[:,3,5,:4]],axis=1)
 x,y,z=edge.transpose(2,0,1)
 w=np.interp(z,roof[:,2],roof[:,0]);h=np.interp(z,roof[:,2],roof[:,1])
 t=np.linspace(0,1,11)[None,None,:,None]
 ridge=p[:,2:4,-1]
 dens=ridge[:,:,:-1,None,:]*(1-t[:,None])+ridge[:,:,1:,None,:]*t[:,None]
 hz=dens[...,2]
 over=dens[...,1]-np.interp(hz,roof[:,2],roof[:,1])
 over=np.maximum(over+1.8,0)*np.clip((hz-691)/12,0,1)*np.clip((1809-hz)/15,0,1)
 return h-y,w-x,over
def fun(x):
 x=x.reshape(-1,100)
 p,n=grid(x)
 err,overlap,s,k,di=compare(p)
 a=base+x[:,:96].reshape(-1,4,8,3)*sd
 d0=a[:,:,[0,3],:];d1=a[:,:,:,:][:,[0,0,1,2]][:,:,[1,2],:]
 d1[:,0]=d0[:,0]*[-1,1,1]
 # conservative sensor spacing at shared vertices
 dist=np.minimum(norm(d0-d1)-2.50,0)/.035
 deviation=((p-ref)*smooth(ref)).sum(4)
 def flat(m):return m.reshape(len(x),-1)
 h,w,over=capfit(p)
 gap=flat(np.minimum(h-2.7,0)/.19)
 margin=flat(np.minimum(w-8,0)/.44)
 target=flat((h-4)/3)
 close=flat((w-19)/5)
 rel=flat(((p-p3)*smooth(p3)).sum(4)/11.)
 return np.column_stack([x*.5,flat((p[:,1,4,4,1]-2149)/.72),flat((p[:,1,5,4,0]-575)/2.),flat(np.minimum(overlap[:,3,3:]-4.3,0)/.13),flat(over/.30),flat((p[:,2,4,0,1]-2161)/.51),flat((p[:,2,4,1,1]-2141)/1.4),flat((p[:,2,4,0,0]-790)/1.9),flat(np.maximum(w-31,0)/2.0),gap,margin,target,close,rel,flat((p[:,3,4,4,:]-[381,2062,2078])/[.61,.67,3]),flat((p[:,3,5,4,:]-[319,2138,1919])/[4,2,6]),flat((p[:,2,0,0,:]-[1445,1558,649])/[.5,.8,5]),flat(err*np.array([.48,1,1,1,1,.48])[None,None,:,None]/.00135),flat(dist),flat(np.maximum(abs(deviation)-20,0)/4.),flat(deviation/13),flat((overlap-2.25)/1.7),flat(np.minimum(overlap-1.75,0)/.055),flat(k/4.),flat((s+.008)/.14),flat(np.maximum(s+.004,0)/tol),flat(di/.13),flat(np.maximum(p[:,3,:,-1,2]-2328,0)),flat((p-ref)/31),flat((smooth(p)-smooth(ref))/.048)])
def jac(x):
 e=.00001
 return ((fun(x+e*np.eye(len(x)))-fun(x))/e).T
if __name__=='__main__':
 x=np.zeros(100);x[96:]=[.55,-.4,.5,-.5]
 if len(sys.argv)>2:x=np.load(sys.argv[2]).ravel()
 show(x)
 for tol,it in [(.036,15),(.010,16)]:
  res=least_squares(lambda x:fun(x)[0],x,jac=jac,max_nfev=it,verbose=1,bounds=(-5.,5.))
  x=res.x;show(x)
  print([u.round(1) for u in capfit(grid(x)[0])[:2]]);np.save('seat'+sys.argv[1],x)
