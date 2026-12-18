from export17 import *
from hybridfit.codec import sample
def metrics(items):
 xs=[]
 for i in [101,103,105,107]:
  sp=Spec(**items[names[i]]['spec'])
  t=checked(sp)
  p,n=t.grid();p=t.machine(p+n*t.h)*400
  if p[0,0,2]>-600 and i==101:print('rev')
  xs.append(p)
 for a,b in zip(xs,xs[1:]):
  z=a[:,-1]-b[:,0];aa=a[:,-1]-a[:,-2];bb=b[:,1]-b[:,0];v=np.gradient(a[:,-1]+b[:,0],axis=0)
  def norm(w):return w/np.linalg.norm(w,axis=-1)[:,None]
  A=norm(np.cross(aa,v));B=norm(np.cross(bb,v))
  print('angle',np.round(np.degrees(np.arccos((A*B).sum(1))),1),'step',np.round((z*(A+B)).sum(1)*.5,1),'overlap',np.round((norm(aa+bb)*z).sum(1),1))
if __name__=='__main__':metrics(load(sys.argv[1]+'/skins.json')['records'])
