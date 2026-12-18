# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import numpy as np,zipfile,json,hashlib,sys
from logbook import log
def load(path):
 with zipfile.ZipFile(path) as z:
  files=[p for p in z.namelist() if p.lower().endswith('.obj')]
  if len(files)!=1:raise ValueError(files)
  data=z.read(files[0])
 verts=[];groups={};name='default'
 for line in data.splitlines():
  if line.startswith(b'v '):verts.append([float(x) for x in line.split()[1:4]])
  elif line.startswith((b'g ',b'o ')):name=line[2:].decode('utf8','replace').strip()
  elif line.startswith(b'f '):
   idx=[int(a.split(b'/')[0]) for a in line.split()[1:]]
   idx=[i-1 if i>0 else len(verts)+i for i in idx]
   groups.setdefault(name,[]).extend((idx[0],idx[k],idx[k+1]) for k in range(1,len(idx)-1))
 v=np.array(verts);f=np.array([p for g in groups.values() for p in g])
 assert f.min()>=0 and f.max()<len(v) and np.isfinite(v).all()
 return v,f,groups,hashlib.sha256(data).hexdigest()
if __name__=='__main__':
 path,folder=sys.argv[1:];d=Path(folder);d.mkdir(exist_ok=True,parents=True)
 v,f,g,h=load(path)
 np.savez(d/'mesh.npz',v=v,f=f,offsets=np.cumsum([0]+list(map(len,g.values()))))
 info={'path':path,'hash':h,'bounds':[v.min(0).tolist(),v.max(0).tolist()],'groups':list(g)}
 (d/'input.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 with open(d/'bounds.txt','w') as file:
  for i,(name,faces) in enumerate(g.items()):
   a=v[np.array(faces).flatten()]
   print(i,name,len(faces),*np.r_[a.min(0),a.max(0)].round(3),file=file)
 log(f'{folder} 解析原包成功。OBJ SHA256 {h}，{len(v)} 顶点，{len(f)} 三角面，{len(g)} 组。分组与边界见 bounds.txt。')
