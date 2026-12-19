# Besiege LowPoly | xsd | T29 exterior case
import numpy as np,json,trimesh as tr
from pathlib import Path
data=np.load('input/mesh.npz');v,f,o=[data[x] for x in ['v','f','offsets']]
a=np.load('inventory/faces.npz');g=a['group'];i=a['island'];p=a['patch'];t=v[f]

import sys
from interfaces import project

def depth(t,cx,cz,w,h,step=5):
 c={'size':[int(w/step),int(h/step)],'origin':[cx*.001,0,cz*.001],'step':step*.001,'col':[1,0,0],'row':[0,0,1],'min_span':.02,'tolerance':.02}
 return project(t,c)*1000

def inspect(name):
 geo=tr.load(name+'/readback.glb',force='scene').geometry
 rows=json.load(open(name+'/plan.json'))
 def tri(ids):return np.concatenate([geo[u].triangles for j in ids for u in rows[j]['units']])
 regions=[
 ('hull',t[(i==0)|np.isin(g,[40,41])],tri([0,4,5,16]),(-1020,2090,2040,700)),
 ('glacis',t[i==0],tri([0,4,5]),(-480,2100,960,630)),
 ('lids',t[np.isin(g,[40,41])],tri([16]),(-1100,1970,2200,750)),
 ('ports',t[np.isin(g,[69,70])],tri([39]),(-900,-90,1800,700)),
 ('ridge',t[i==2845],tri([33,35,36,44]),(-495,1900,990,217)),
 ('roof',t[i==2845],tri([33,35,36,44]),(-550,780,1100,1270))]
 result={}
 for key,src,dst,rc in regions:
  a,b=[depth(h,*rc,step=3) for h in (src,dst)]
  ok=np.isfinite(a)&np.isfinite(b)
  if key in ('hull','glacis'):ok&=a>1380
  dist=abs(a[ok]-b[ok])
  stats={'mean_mm':round(float(np.mean(dist)),2),'p95_mm':round(float(np.percentile(dist,95)),2)}
  if key in ('lids','ports'):
   c=depth(tri([0,4,5] if key=='lids' else [33,35,36]),*rc,step=3)
   stats.update(plan_iou=round(float(np.count_nonzero(ok)/np.isfinite(np.maximum(a,b)).sum()),4),
   buried_pct=round(100*float(((b<c)&np.isfinite(b)).sum()/np.isfinite(b).sum()),3))
  result[key]=stats
 print(name,result)
 Path(name+'/details.json').write_text(json.dumps(result,indent=2))
for name in sys.argv[1:]:inspect(name)
