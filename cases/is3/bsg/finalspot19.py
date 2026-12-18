import numpy as np,json,trimesh as tr,sys
import os
sys.path.insert(0, os.environ.get('LPBENCH_TOOLS', str(Path(__file__).resolve().parents[3]/'tools')))
from hybridfit.ray import engine
a=json.load(open('IS-3_150_R3/cameras.json'))['shots'][0]
for d in ['IS-3_150_R3','IS-3_R2_150']:
 sc=tr.load(d+'/back.glb',force='scene')
 by=list(sc.geometry);L=[sc.geometry[q] for q in by];ix=np.repeat(by,[len(m.faces) for m in L]);u=tr.util.concatenate(L);e=engine(u)
 for x,y in [(800,261),(318,420)]:
  coords=np.array([(xx,yy) for xx in range(x-2,x+3) for yy in range(y-2,y+3)])
  rays=-np.array(a['out'])+(coords[:,:1]+.5-500)*.036/85*np.array(a['right'])+(299.5-coords[:,1:])*.036/85*np.array(a['up'])
  v,i,j=e.intersects_location(np.tile(a['eye'],(len(rays),1)),rays,multiple_hits=False)
  print(d,np.unique(ix[j],return_counts=True))
  for k in set(ix[j]):print(k,np.round(v[ix[j]==k].mean(0),4))
