# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Adaptive, registered comparison renders. Receives JSON from cameras.py."""
from pathlib import Path
import json,sys
import numpy as np
import bpy as b
from mathutils.bvhtree import BVHTree
from mathutils import Matrix
sys.path.insert(0,str(Path(__file__).parent))
from autoview import frame,overview,sphere,sample,fit,unit
root=Path(sys.argv[sys.argv.index('--')+1])
cfg=json.loads((root/'job.json').read_text(encoding='utf8'))
data=np.load(cfg['src'])
xyz=data['v'];tri=xyz[data['f']]
axes,warn=frame(tri,cfg.get('frame'))
key=cfg['seed']
scenes=[]
for i in range(len(cfg['models'])):
 a=np.load(root/f'scene{i}.npz');scenes.append((a['v'],a['f']))
trees=[BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True) for v,f in scenes]
bounds=np.vstack([v for v,f in scenes]);scale=np.linalg.norm(np.ptp(bounds,axis=0))
shots=[];cuts=[]
for title,d in overview(tri,axes,key):
 shots.append(dict(name=title,**fit(bounds,d,axes)))
def visible(tree,pos,target,advance):
 rays=target-pos;length=np.linalg.norm(rays,axis=1)
 out=[]
 for p,l in zip(rays,length):
  hit=tree.ray_cast((pos+advance*p/l).tolist(),(p/l).tolist())[3]
  out.append(hit is not None and abs(l-hit-advance)<scale*.0005)
 return np.array(out)
def clip_triangles(lo,hi):
 # Small boxes may cut the interior of a single large polygon.
 ok=(tri.max(1)>=lo).all(1)&(tri.min(1)<=hi).all(1)
 result=[]
 for t in tri[ok]:
  poly=list(t)
  for k in range(3):
   for sign,cut in [(1,lo[k]),(-1,hi[k])]:
    out=[]
    for a,c in zip(poly[-1:]+poly[:-1],poly):
     inside=(c[k]-cut)*sign>=0
     if inside!=((a[k]-cut)*sign>=0):out.append(a+(c-a)*((cut-a[k])/(c[k]-a[k])))
     if inside:out.append(c)
    poly=out
  result.extend([poly[0],a,c] for a,c in zip(poly[1:],poly[2:]))
 return np.array(result)
for j,roi in enumerate(cfg['regions']):
 lo,hi=np.array(roi['box'])
 centers=tri.mean(1)
 targets=(centers>=lo).all(1)&(centers<=hi).all(1)
 t=tri[targets]
 if len(t)<8:
  t=clip_triangles(lo,hi)
  if not len(t):
   warn.append(roi['name']+' empty source region: inspect both sides')
   corners=np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T
   for sign in (1,-1):shots.append(dict(name=roi['name'],coverage=0.,**fit(corners,axes[2]*sign+.37*axes[1],axes,lens=62,margin=.95)))
   continue
 pts,ns=sample(t,320,key+str(j))
 good=((pts>=lo)&(pts<=hi)).all(1)
 pts=pts[good][:155];ns=ns[good][:155]
 if not len(pts):raise ValueError('Degenerate region '+roi['name'])
 corners=np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T
 # Score by actual line of sight, facing and new visible surface on the second shot.
 options=[]
 for d in sphere(65,key+roi['name'])@axes:
  a=fit(corners,d,axes,lens=62,margin=.95)
  pos=np.array(a['eye'])
  mask=visible(trees[0],pos,pts,0)
  dots=abs(ns@d)
  value=mask*(.28+.72*dots)
  options.append((d,mask,value,a))
 rank=[v.mean() for _,m,v,_ in options]
 i=int(np.argmax(rank))
 d0,seen,quality,_=options[i]
 other=[np.mean(v*(1-quality))+.06*(1-abs(d@d0)) if d@d0<.8 and m.any() else -1 for d,m,v,a in options]
 if max(other)<0:other=[1-abs(d@d0) for d,m,v,a in options]
 for k in [i,int(np.argmax(other))]:
  d,mask,score,a=options[k]
  shots.append(dict(name=roi['name'],coverage=float(mask.mean()),**a))
 if (seen|options[int(np.argmax(other))][1]).mean()<.2:
  warn.append(roi['name']+' occluded: generated separate section')
  extra=[]
  for d,mask,value,a in options:
   pos=np.array(a['eye'])
   depth=(pos-pts)@d
   front=np.quantile(depth,.25)
   eligible=depth>front
   # Intersect the same near clipping plane in all three scenes.
   ok=np.zeros(len(pts),dtype=bool)
   for r in np.where(eligible)[0]:
    step=front*np.linalg.norm(pts[r]-pos)/depth[r]
    ok[r]=visible(trees[0],pos,pts[r:r+1],step)[0]
   extra.append(((ok*(~seen)*(.3+.7*abs(ns@d))).mean(),dict(name='section '+roi['name'],clip=float(front),**a)))
  cuts.append(max(extra,key=lambda e:e[0])[1])
shots.extend(cuts)
(root/'cameras.json').write_text(json.dumps(dict(axes=axes.tolist(),warnings=warn,shots=shots),indent=2,ensure_ascii=False),encoding='utf8')
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene;s.world=b.data.worlds.new('Inspection');s.world.color=(.74,.764,.78)
s.render.engine='BLENDER_WORKBENCH'
sh=s.display.shading;sh.color_type='SINGLE';sh.single_color=(.42,.52,.388);sh.show_cavity=True;sh.cavity_type='BOTH';sh.show_object_outline=False
s.render.resolution_percentage=100;s.render.resolution_x=1000;s.render.resolution_y=600
b.ops.object.camera_add();cam=b.context.object;s.camera=cam
cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.clip_start=scale*.003;cam.data.clip_end=scale*12
convert=Matrix(((1,0,0,0),(0,0,-1,0),(0,1,0,0),(0,0,0,1)))
for i,(v,f) in enumerate(scenes):
 folder=root/str(i);folder.mkdir(exist_ok=True)
 if i==0:
  me=b.data.meshes.new('source');me.from_pydata(v.tolist(),[],f.tolist());me.update()
  ob=b.data.objects.new('source',me);s.collection.objects.link(ob);ob.matrix_world=convert
 else:b.ops.import_scene.gltf(filepath=cfg['models'][i])
 for k,a in enumerate(shots):
  mat=np.eye(4);mat[:3]=np.column_stack([a[q] for q in ('right','up','out','eye')])
  cam.matrix_world=convert@Matrix(mat.tolist());cam.data.lens=a['lens']
  cam.data.clip_start=a.get('clip',scale*.003)
  s.render.filepath=str(folder/f'{k}.png')
  b.ops.render.render(write_still=True)
  if k==0 and i==len(scenes)-1 and i>0:
   for area in b.context.screen.areas:
    if area.type=='VIEW_3D':
     area.spaces.active.region_3d.view_perspective='CAMERA'
   b.ops.wm.save_as_mainfile(filepath=str(root/'candidate.blend'))
 for ob in list(s.objects):
  if ob!=cam:b.data.objects.remove(ob,do_unlink=True)
