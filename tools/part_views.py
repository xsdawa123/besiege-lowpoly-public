# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys,json
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
d,size=sys.argv[sys.argv.index('--')+1:];d=Path(d);size=int(size)

sys.path.insert(0,str(Path(__file__).parent))
from autoview import sphere,sample,unit
for i,item in enumerate(json.loads((d/'measure.json').read_text(encoding='utf8'))):
 a=np.load(d/f'{i}.npz');pts=np.concatenate([a['src'],a['dst']]).reshape(-1,3)
 origin=(pts.min(0)+pts.max(0))/2
 span=max(np.linalg.norm(np.ptp(pts,axis=0)),1e-12)
 step=1.04/size;out=dict(span=span,near=span*.5,pixel=span*step)
 # Use each source part's principal axes, then optimise the other two angles.
 apts,normal=sample(a['src'],384,'part'+str(i))
 basis=np.asarray(item['axes'])
 dirs=[sign*q for q in basis for sign in (1,-1)]+list(sphere(2,'fallback')@basis)
 if len(normal):
  vectors=sphere(112,'oblique'+str(i))@np.array(item['axes'])
  n=normal@vectors.T
  seen=np.abs(normal@basis.T).max(axis=1)
  score=(np.maximum(abs(n)-seen[:,None],0)+.25*abs(n)*(1-abs(n))).mean(0)
  score[abs(vectors@basis.T).max(axis=1)>.918]=-10
  first=vectors[score.argmax()]
  score[abs(vectors@first)>.85]=-20
  second=vectors[np.argmax(score-.055*abs(vectors@first))]
  dirs[-2:]=[first,second]
 out['directions']=np.asarray(dirs)
 for key in ['src','dst']:
  points=(a[key].reshape(-1,3)-origin)/span
  images=np.zeros((len(dirs),size,size),np.float32)
  if len(points):
   b=BVHTree.FromPolygons(points.tolist(),np.arange(len(points)).reshape(-1,3).tolist(),all_triangles=True)
   for j,axis in enumerate(dirs):
    eye=np.array(axis)/np.linalg.norm(axis)
    u=np.cross(basis[1] if abs(eye@basis[1])<.92 else basis[2],eye);u/=np.linalg.norm(u);v=np.cross(eye,u)
    t=(np.arange(size)+.5-size/2)*step
    grid=eye+t[None,:,None]*u-t[:,None,None]*v
    ray=(-eye).tolist()
    depths=[b.ray_cast(start,ray)[3] or 0 for start in grid.reshape(-1,3).tolist()]
    images[j]=np.asarray(depths).reshape(size,size)*span
  out[key]=images
 np.savez_compressed(d/f'{i}_views.npz',**out)
