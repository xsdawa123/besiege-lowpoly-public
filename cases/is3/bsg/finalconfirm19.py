from pathlib import Path
import json,sys
import trimesh as tr
from normals19 import *
import best19 as opt
d=Path("IS-3_150_R3")
metrics={}
for f,probe,order in [(Path("IS-3_R2_150"),'normals19',[0]*4),(d,'normals19final',[1,0,1,0])]:
 opt.cfg=order
 records=json.loads((f/'skins.json').read_text())['records']
 sc=tr.load(f/'back.glb',force='scene')
 Ns=[];Ps=[]
 for k,p,n,t in raw(probe):
  i=int(k.split('_')[-1]);name=f'part_{i:03}';spec=records[name]['spec']
  coords=(p*spec['scale']+spec['pos'])/2.5
  m=tr.Trimesh(coords,t,vertex_normals=n,process=False)
  sc.geometry[name]=m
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
s=Path('compare/render.py').read_text(encoding='utf8')
s=s.replace('shots=[big[0],small[0],big[3],big[6],big[4]]',"""def shot(name,v):
 pts=np.array(np.meshgrid([-1.13,1.13],[1.453,2.467],[-.73,2.37])).reshape(3,-1).T
 return dict(name=name,**fit(pts,np.array(v,dtype=float),axes,lens=85,margin=.96))
shots=[shot('flank',[-.92,.18,.39]),shot('other',[1,.22,.14]),shot('rear',[.68,.18,-.75]),big[0]]""").replace('sh.show_cavity=True','sh.show_cavity=False').replace("if k==0 and","if False and")
(d/'render.py').write_text(s)
(d/'job.json').write_text(json.dumps(dict(models=[str((d/(k+'_normals.glb')).resolve()) for k in metrics])))
