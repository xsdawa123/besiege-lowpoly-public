from mesh import *
from planes import planes
from scipy.spatial import ConvexHull
def hull(p,tol=.009):
 p=p[ConvexHull(p).vertices]
 while len(p)>3:
  a=p-np.roll(p,1,axis=0);b=np.roll(p,-1,axis=0)-p
  e=abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(np.linalg.norm(a+b,axis=1),1e-10)
  if e.min()>tol:break
  p=np.delete(p,e.argmin(),axis=0)
 return p
def cut(a,h,ids):
 w=t[np.isin(g,ids)];d=w[:,:,a]-h
 i,j=np.nonzero((d<0)!=(np.roll(d,-1,axis=1)<0));k=(j+1)%3
 return np.delete(w[i,j]+(w[i,k]-w[i,j])*(d[i,j]/(d[i,j]-d[i,k]))[:,None],a,axis=1)
if __name__=='__main__':
 for s in sys.argv[1:]:
  i,*r=map(int,s.split(':'));print('g',i)
  for area,n,q in planes(v,f[o[i]:o[i+1]])[:r[0] if r else 3]:
   print(round(area,3),fmt(q[:8],1000))
