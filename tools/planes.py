# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import numpy as np,trimesh as t
from scipy.spatial import ConvexHull
from pathlib import Path
def planes(v,f):
 m=t.Trimesh(v,f,process=True)
 out=[]
 for i in m.facets:
  area=m.area_faces[i].sum()
  if area<.008:continue
  normal=m.face_normals[i[0]];a=m.triangles[i].reshape(-1,3)
  try:poly=a[ConvexHull(np.delete(a,abs(normal).argmax(),1)).vertices]
  except Exception:continue
  out.append((area,normal,poly))
 return sorted(out,key=lambda x:-x[0])
if __name__=='__main__':
 import sys
 d=Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/source');o=np.load(d/'mesh.npz');w=o['offsets'];v=o['v'];f=o['f']
 for label,k,j in [('up',58,62),('base',0,4)]:
  p=planes(v,f[w[k]:w[j]])
  with open(d/(label+'.txt'),'w') as fp:
   for i,(area,n,a) in enumerate(p):
    q=np.unique(a.round(3),axis=0)
    print(i,round(area,3),*n.round(3),'|',*q.flatten()[:18],file=fp)
