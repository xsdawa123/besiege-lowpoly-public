from mesh import *
import trimesh as tr
from hybridfit.ray import engine,cast
for i in [36,25,51,38]:
 m=tr.Trimesh(*[v,f[g==i]])
 print(i)
 for a in sorted(m.facets,key=lambda s:m.area_faces[s].sum(),reverse=True)[:6]:
  print(round(m.area_faces[a].sum(),3),fmt(m.vertices[np.unique(m.faces[a])][:9],1000))
m=tr.Trimesh(v,f[g==61]);e=engine(m)
a,h=np.meshgrid(np.arange(0,181,15),np.arange(1540,2271,50))
d=np.c_[np.sin(np.radians(a.ravel())),a.ravel()*0,-np.cos(np.radians(a.ravel()))]
p=cast(e,d*2+[0,0,.655]+np.c_[h.ravel()*0,h.ravel()/1000,h.ravel()*0],-d)
print('r',a[0])
for k,b in zip(h[:,0],((p-[0,0,.655])*d).sum(1).reshape(a.shape)):print(k,fmt(np.nan_to_num(b),1000))
