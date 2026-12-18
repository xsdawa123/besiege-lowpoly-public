"""General primitive construction. Input coordinates are in the source scene."""
import numpy as np,trimesh as tr,json
from pathlib import Path
from scipy.spatial import cKDTree
class Scene:
 def __init__(self,folder):
  folder=Path(folder)
  a=np.load(folder/'mesh.npz');self.v=a['v'];self.f=a['f'];self.offsets=a['offsets']
  self.names=json.loads((folder/'input.json').read_text())['groups']
  self.items=[];self.labels=[];self.anchors=[];self.layer='lower';self.section='base';self.trees={}
 def canonical(self,order):
  if len(set(self.names))!=len(order) or set(self.names)!=set(order):raise ValueError('Use a new scene plan for a new asset')
  g={name:self.f[self.offsets[i]:self.offsets[i+1]] for i,name in enumerate(self.names)}
  self.f=np.vstack([g[name] for name in order]);self.names=order
  self.offsets=np.cumsum([0]+[len(g[name]) for name in order])
  self.trees.clear()
 def region(self,*idx):
  if idx not in self.trees:
   q=np.concatenate([self.f[self.offsets[i]:self.offsets[i+1]] for i in idx])
   self.trees[idx]=cKDTree(self.v[np.unique(q)])
  return self.trees[idx]
 def bounds(self,*idx):
  t=self.region(*idx);return np.array([t.mins,t.maxes])
 def pick(self,q,idx,limit=.065):
  tree=self.region(*idx)
  d,i=tree.query(q)
  if d>limit:raise ValueError((self.section,'feature not located',q,d))
  p=tree.data[i];self.anchors.append([list(q),p.tolist(),float(d)])
  return p
 def add(self,m,color,kind):
  if not m.is_volume:raise ValueError(self.section)
  self.labels.append(dict(layer=self.layer,zone=self.section,color=color,kind=kind))
  self.items.append(m)
 def prism(self,base,delta,c=0):
  a=np.array(base,dtype=float);center=a.mean(0)
  n=np.linalg.svd(a-center)[2][-1]
  miss=(a-center)@n
  if abs(miss).max()>.008:raise ValueError((self.section,'not planar',a,miss))
  a-=miss[:,None]*n
  m=tr.convex.convex_hull(np.vstack([a,a+delta]))
  if len(a) not in (3,4) or len(m.vertices)!=2*len(a):raise ValueError((self.section,'bad base',a))
  self.add(m,c,'prism%d'%len(a))
 def profile(self,x0,x1,zy,c=0):
  self.prism([(x0,y,z) for z,y in zy],[x1-x0,0,0],c)
 def box(self,x0,x1,y0,y1,z0,z1,c=0):self.profile(x0,x1,[(z0,y0),(z1,y0),(z1,y1),(z0,y1)],c)
 def cyl(self,a,b,r,c=0):self.add(tr.creation.cylinder(radius=r,sections=32,segment=[a,b]),c,'circle')
 def save(self,d):
  d=Path(d);d.mkdir(parents=True,exist_ok=True)
  for k in ['lower','upper','all']:
   scene=tr.Scene()
   for i,(part,label) in enumerate(zip(self.items,self.labels)):
    if k=='all' or label['layer']==k:
     name='part_%03d'%i;scene.add_geometry(part,node_name=name,geom_name=name)
   scene.export(str(d/(k+'.glb')))
  (d/'units.json').write_text(json.dumps(self.labels,indent=1));(d/'anchors.json').write_text(json.dumps(self.anchors))
  print(len(self.items),'units',len(self.anchors),'anchors')
  print({k:sum(x['zone']==k for x in self.labels) for k in sorted(set(x['zone'] for x in self.labels))})
  union=tr.boolean.union(self.items,engine='manifold')
  pieces=union.split(only_watertight=False)
  print('shells',len(pieces),'watertight',union.is_watertight,'volume',union.volume)
  for m in pieces[:12]:print(len(m.faces),m.bounds.round(4).flatten())
  union.export(d/'joined.glb')
  report=dict(count=len(self.items),shells=len(pieces),water=bool(union.is_watertight),volume=float(union.volume),triangles=len(union.faces))
  (d/'topology.json').write_text(json.dumps(report))
  return report
