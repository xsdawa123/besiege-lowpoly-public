from sec import *
from interfaces import project
from PIL import Image
d=Path(sys.argv[1])
for name,idx,x,z,w,h in [('lower',(g<61)|(g>73),-1.65,-3.5,825,1775),('upper',(g>=61)&(g<=73),-1.5,-.8,750,850)]:
 u=tr.load(d/(name+'.glb'),force='mesh')
 r=engine(u)
 xx,zz=np.meshgrid(x+.004*np.arange(w),z+.004*np.arange(h))
 o=np.c_[xx.ravel(),np.full(xx.size,4.),zz.ravel()]
 for k,j in [('top',1),('bot',-1)]:
  o[:,1]=j*4
  a=cast(engine(tr.Trimesh(t[idx].reshape(-1,3),np.arange(t[idx].size//3).reshape(-1,3))),o,np.tile([0.,-j,0.],(len(o),1)))[:,1].reshape(xx.shape)
  b=cast(r,o,np.tile([0.,-j,0.],(len(o),1)))[:,1].reshape(xx.shape)
  im=np.zeros((*xx.shape,3),np.uint8);im[np.isfinite(a+b)]=[77,93,99]
  im[(b-a)*j<-.09]=[230,167,45];im[(b-a)*j<-.21]=[255,53,44];im[(b-a)*j>.09]=[51,159,255];im[~np.isfinite(b)&np.isfinite(a)]=[255,0,180]
  im[np.isfinite(b)&~np.isfinite(a)]=[122,64,188]
  p=Image.fromarray(im);p.thumbnail((570,775));p.save(d/(name+k+'.png'))
