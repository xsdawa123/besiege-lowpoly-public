from pathlib import Path
import numpy as np
def norm(v):return np.linalg.norm(v,axis=-1,keepdims=True)
def unit(v):return v/np.maximum(norm(v),1.e-14)
def raw(d):
 text=Path(d+'/results.txt').read_text()
 for s in text.split('case ')[1:]:
  k=s.split()[0]
  def arr(a):return np.array([list(map(float,line.split()[1:])) for line in s.splitlines() if line.startswith(a+' ')])
  p=arr('m');n=arr('n');t=arr('indices').astype(int).reshape(-1,3)
  t=t[t[:,0]!=t[:,1]]
  yield k,p,n,t
if __name__=='__main__':
 for k,p,n,t in raw('normals19'):
  v=p[t];a,b,c=v.transpose(1,0,2)
  print(k,len(p),len(n),t.shape,t[:3].tolist(),p[:2].round(2))
  x=np.cross(b-a,c-a)
  for y in [x,unit(x)]:
   z=np.zeros_like(p)
   for i in range(3):np.add.at(z,t[:,i],y)
   print('diff',np.max(norm(n-unit(z))),np.mean(norm(n-unit(z))))
  break
