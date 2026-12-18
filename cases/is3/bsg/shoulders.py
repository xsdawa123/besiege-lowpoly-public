from pathlib import Path
import sys,trimesh as tr,numpy as np,json
import os
sys.path.insert(0, os.environ.get('LPBENCH_TOOLS', str(Path(__file__).resolve().parents[3]/'tools')))
from hybridfit.ray import cast,engine
d=Path(sys.argv[1])
s=np.load('../input/mesh.npz')
r={}
for model in ['IS-3_150',str(d)]:
 sc=tr.load(Path(model)/'back.glb',force='scene')
 u=tr.util.concatenate([sc.geometry[k] for k in sc.geometry if int(k[-3:]) in list(range(56,93))+[102,104,106,108,112,114,116,118]])
 e=engine(u)
 stats={}
 for i in [36,38]:
  m=tr.Trimesh(s['v'],s['f'][slice(*s['offsets'][i:i+2])])
  # Outermost layer at three measured folds; normals face forwards and out.
  a=m.triangles[m.area_faces.argsort()[::-1][:6]]
  a=a[np.argsort(-a.mean(axis=1)[:,1])][:6]
  plates=[]
  for b in sorted(a,key=lambda v:-np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0]))):
   if any(np.linalg.norm(p.mean(0)-b.mean(0))<.02 for p in plates):continue
   plates.append(b)
  errs=[]
  for plate in plates:
   A,B,C=plate
   x,y=np.meshgrid(np.arange(2,98)*.01,np.arange(2,98)*.01)
   ok=(x+y<=.98)
   pts=A+(B-A)*x[ok,None]+(C-A)*y[ok,None]
   n=np.cross(B-A,C-A);n=n/np.linalg.norm(n)*np.sign(n[1])
   rays=np.tile(n,(len(pts),1))
   hit=cast(e,pts+.17*rays,-rays)
   errs.extend(((hit-pts)@n*1000).tolist())
  a=np.array(errs);stats[str(i)]=dict(count=len(a),miss=int((~np.isfinite(a)).sum()),deep30=int((a<-30).sum()),p95mm=float(np.nanpercentile(abs(a),95)),median_mm=float(np.nanmedian(abs(a))))
 print(model,stats);r[model]=stats
(d/'shoulders.json').write_text(json.dumps(r,indent=1))
