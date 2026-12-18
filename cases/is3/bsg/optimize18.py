import numpy as np
from pathlib import Path
from scipy.optimize import least_squares
s=Path('refine.py').read_text()
exec(s[s.index('lo=['):s.index('if Path("opt18')])
base=np.array(lo+mid+hi,float)
sd=np.full(base.shape,22.);sd[:9,1]=3;sd[14:,1]=7
sd[[0,9,14],0]=.01
sd[[8,13,22]]=[6,7,8]
sd[4,0]=4;sd[2,:]=[10,3,10];sd[16:18,0]=6;sd[18:,:]=[9,9,15]
sd[9:13,:]=[17,14,17];sd[9,0]=.01
def norm(v):return np.linalg.norm(v,axis=-1,keepdims=True)
def unit(v):return v/norm(v)
def curve(a,b,m,u):
 r=a-m;s=b-m
 # rotation from -s to r, clamped by the game
 x=-unit(s);y=unit(r);t=1+np.maximum(np.sum(x*y,-1,keepdims=True),.70710678)
 w=np.cross(x,y);z=np.sqrt(t*t+norm(w)**2);w=w/z;t=t/z
 def rot(a,w):return a+2*np.cross(w,np.cross(w,a)+t*a)
 path=np.stack([a+rot(r,w),a,m,b,b+rot(s,-w)],axis=-2)
 k=(2*u).astype(int).clip(0,1)
 v=(u*2-k)[:,None]
 A,B,C,D=[path[...,k+i,:] for i in range(4)]
 return .5*((-A+3*B-3*C+D)*v**3+(2*A-5*B+4*C-D)*v**2+(C-A)*v+2*B)
def grid(x):
 p=base+x.reshape(-1,23,3)*sd
 q=p[:,[[0,2,16,14],[2,4,18,16],[4,6,20,18],[6,8,22,20]]]
 m=p[:,[[1,10,15,9],[3,11,17,10],[5,12,19,11],[7,13,21,12]]]
 q=q+6*unit(q-m[:,:,[0,0,2,2]])
 m[:,:,[1,3]]+=6*unit(m[:,:,[1,3]]-m[:,:,[0,2]].mean(2,keepdims=True))
 u,v=np.meshgrid(np.arange(6)/5,np.arange(6)/5)
 u1=u.copy();v1=v.copy();u1[:,-1]=.94;v1[-1,:]=.94;u1[[0,-1],0]=.06;v1[0,[0,-1]]=.06
 U=np.concatenate([u,u1,u1+.05,u1],axis=0).ravel()
 V=np.concatenate([v,v1,v1,v1+.05],axis=0).ravel()
 t=np.r_[U,V,1-U,1-V]
 a,b,c,d=[z[:,:,None,:] for z in q.transpose(2,0,1,3)]
 bot,right,top,left=[curve(q[:,:,i],q[:,:,(i+1)%4],m[:,:,i],h) for i,h in enumerate([U,V,1-U,1-V])]
 U=U[:,None];V=V[:,None]
 y=(1-V)*(bot-a*(1-U)-b*U)+V*(top-d*(1-U)-c*U)+left*(1-U)+right*U
 P,T,B,C=np.split(y,4,axis=2)
 n=unit(np.cross(C-T,B-T))
 return (P+34*n).reshape(-1,4,6,6,3),n.reshape(-1,4,6,6,3)
def fun(x):
 x=x.reshape(-1,69);p,n=grid(x)
 def adj(y):
  l=y[:,:,:,-1][:,[0,0,1,2]].copy()
  l[:,0]=y[:,0,:,0]*[-1,1,1]
  return l,y[:,:,:,0]
 a,b=adj(p)
 t,r=adj(n)
 z=a-b
 v=unit(np.gradient(a+b,axis=2))
 A,B=adj(np.diff(p,axis=3))
 A[:,0]*=-1
 l=unit(np.cross(v,A));r2=unit(np.cross(v,B))
 step=(z*(l+r2)*.5).sum(3)
 tangent=unit(A+B)
 overlap=(tangent*z).sum(3)
 def flat(m):return m.reshape(len(x),-1)
 return np.column_stack([x,flat((l-r2)/.038),flat(step/.42),flat((t-r)/.082),flat(np.minimum(overlap-3,0)*2),flat(np.maximum(p[:,3,:,-1,2]-2328,0))])
def jac(x):
 e=.00002
 return ((fun(x+e*np.eye(len(x)))-fun(x))/e).T
x=np.zeros(69)
print('baseline',np.linalg.norm(fun(x)),flush=True)
res=least_squares(lambda x:fun(x)[0],x,jac=jac,max_nfev=10,verbose=1,bounds=(-1.55,1.55))
x=res.x
y=base+x.reshape(-1,3)*sd
print(y.round(1))
np.save('opt18.npy',y)
