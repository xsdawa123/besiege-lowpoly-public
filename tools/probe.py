# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import numpy as np,sys
from mathutils.bvhtree import BVHTree
from pathlib import Path
d,mode=sys.argv[sys.argv.index('--')+1:]
d=Path(d)
box=np.load(d/'bbox.npy')
center=box.mean(0);diag=np.linalg.norm(box[1]-box[0])
step=np.sort(box[1]-box[0])[1]/(200 if mode=='dev' else 239)
dirs=np.eye(3)
if mode!='dev':
 dirs=np.array([[1,.31,.52],[.4,1,-.28],[-.59,.23,1],[.61,-.77,.89],[-.64,-.63,.97]])
if mode=='final':
 dirs=np.array([[.38,.97,.13],[.93,-.09,.41],[-.42,.55,1],[.36,.17,1],[-.84,.27,.51]])
 step=np.sort(box[1]-box[0])[1]/227
if mode.startswith('auto'):
 sys.path.insert(0,str(Path(__file__).parent))
 from autoview import frame,select,rng_for
 raw=np.load(d/'original.npz')
 tri=raw['v'][raw['f']]
 mat,warnings=frame(tri)
 dirs=select(tri,mat,mode)
 import json
 (d/(mode+'_directions.json')).write_text(json.dumps(dict(directions=dirs.tolist(),warnings=warnings)))
 rng=rng_for(mode)
 shift=rng.uniform(.1,.9,2)
 step=np.sort(box[1]-box[0])[1]/rng.integers(227,257)
out={'step':step}
for name in ['original','model']:
 a=np.load(d/(name+'.npz'));b=BVHTree.FromPolygons(a['v'].tolist(),a['f'].tolist(),all_triangles=True)
 clouds=[];masks=[]
 from itertools import product
 for axis in dirs:
  axis=axis/np.linalg.norm(axis);x=np.cross(axis,np.eye(3)[np.argmin(abs(axis))]);x/=np.linalg.norm(x);y=np.cross(axis,x)
  bounds=np.array(list(product(*((box-center).T))))
  w,h=np.ceil(np.max(abs(bounds@np.array([x,y]).T),0)/step).astype(int)+5
  u=(np.arange(-w,w)+(.37 if mode=='dev' else (.213 if mode=="final" else .713)))*step
  v=(np.arange(-h,h)+(.43 if mode=='dev' else (.641 if mode=="final" else .173)))*step
  if mode.startswith("auto"):
   u=(np.arange(-w,w)+shift[0])*step;v=(np.arange(-h,h)+shift[1])*step
  uv=(center+u[:,None,None]*x+v[None,:,None]*y).reshape(-1,3)
  for sign in [-1,1]:
   r=(sign*axis).tolist()
   hits=[b.ray_cast(o,r)[0] for o in (uv-diag*sign*axis).tolist()]
   masks.append(np.packbits(np.fromiter((p is not None for p in hits),dtype=bool)))
   clouds.append(np.array([tuple(p) for p in hits if p is not None],dtype='f'))
 out[name]=np.concatenate(clouds)
 for i,m in enumerate(masks):out[name+str(i)]=m
out['count']=len(masks)
np.savez(d/(mode+'.npz'),**out)
