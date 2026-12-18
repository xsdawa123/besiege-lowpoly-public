from mesh import *
import trimesh as tr
for i in [61,66,0,1,49,72,67,59]:
 m=tr.Trimesh(v,f[o[i]:o[i+1]],process=True)
 ms=sorted(m.split(only_watertight=False,repair=False),key=lambda a:-a.area)
 print(i,len(ms))
 for j,b in enumerate(ms[:10 if i==61 else 4]):
  print(j,round(b.area,3),len(b.faces),fmt(b.bounds,1000))
  if j<7:np.save('s%d-%d.npy'%(i,j),b.triangles)
