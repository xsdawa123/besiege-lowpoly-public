from pathlib import Path
import json,sys
import trimesh as tr
from normals19 import *
import best19 as opt
d=Path("IS-3_150_R4")
metrics={}
for f,probe,order in [(Path("IS-3_150_R3"),'normals19final',[1,0,1,0]),(d,'normals20',[1,0,1,0])]:
 opt.cfg=order
 records=json.loads((f/'skins.json').read_text())['records']
 sc=tr.load(f/'back.glb',force='scene')
 Ns=[];Ps=[]
 for k,p,n,t in raw(probe):
  i=int(k.split('_')[-1]);name=f'part_{i:03}';spec=records[name]['spec']
  coords=(p*spec['scale']+spec['pos'])/2.5
  m=tr.Trimesh(coords,t,vertex_normals=n,process=False)
  sc.geometry[name]=m
  if i==128:continue
  o=0 if i<110 else 36
  Ns.append(np.rot90(n[o:o+36].reshape(6,6,3),-order[(i%10)//2]))
  Ps.append(np.rot90(coords[o:o+36].reshape(6,6,3),-order[(i%10)//2]))
 Ns=np.array(Ns).reshape(2,4,6,6,3);Ps=np.array(Ps).reshape(2,4,6,6,3)
 Ns[1,:,:,:,0]*=-1;Ps[1,:,:,:,0]*=-1
 verify=opt.smooth(Ps)
 assert abs(Ns-verify).max()<2.e-5
 a,b=opt.adj(Ns)
 angle=np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(3),-1,1)))
 _,over,step,_,_=opt.compare(Ps*1000)
 stat=dict(edge_max_degrees=float(angle.max()),sides_max_degrees=angle.max(axis=(0,2)).round(3).tolist(),mean=float(angle.mean()),max_step_mm=float(step.max()),min_overlap_mm=float(over.min()))
 metrics[str(f)]=stat
 print(f,stat)
 sc.export(f'{d}/{f.name}_normals.glb')
(d/'measured.json').write_text(json.dumps(metrics,indent=1))
