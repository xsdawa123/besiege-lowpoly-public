# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import numpy as np,zipfile,json,hashlib,sys
from logbook import log
def load(path, include_materials=False):
 if Path(path).suffix.lower()=='.obj':
  data=Path(path).read_bytes()
 else:
  with zipfile.ZipFile(path) as z:
   files=[p for p in z.namelist() if p.lower().endswith('.obj')]
   if len(files)!=1:raise ValueError(files)
   data=z.read(files[0])
 verts=[];groups={};name='default';materials={};by_group={};material=''
 # Metadata only. Never open mtllib, texture paths or scripts from the source.
 for raw in data.removeprefix(b'\xef\xbb\xbf').splitlines():
  line=raw.strip().replace(b'\t',b' ')
  if line.startswith(b'#'):continue
  # Exporters use embedded hashes as part of object, group and material IDs.
  if line.startswith((b'g ',b'o ',b'usemtl ')):
   line=line.partition(b' #')[0].rstrip()
  else:
   line=line.partition(b'#')[0].rstrip()
  if line.startswith(b'usemtl '):
   material=line[7:].decode('utf8','replace').strip()
   continue
  if line.startswith(b'v '):verts.append([float(x) for x in line.split()[1:4]])
  elif line.startswith((b'g ',b'o ')):name=line[2:].decode('utf8','replace').strip()
  elif line.startswith(b'f '):
   idx=[int(a.split(b'/')[0]) for a in line.split()[1:]]
   if 0 in idx or len(idx)<3:raise ValueError('invalid OBJ face')
   idx=[i-1 if i>0 else len(verts)+i for i in idx]
   if include_materials:
    by_group.setdefault(name,[]).extend([materials.setdefault(material,len(materials))]*(len(idx)-2))
   groups.setdefault(name,[]).extend((idx[0],idx[k],idx[k+1]) for k in range(1,len(idx)-1))
 v=np.array(verts);f=np.array([p for g in groups.values() for p in g])
 assert f.min()>=0 and f.max()<len(v) and np.isfinite(v).all()
 result=v,f,groups,hashlib.sha256(data).hexdigest()
 if not include_materials:return result
 ids=np.array([i for group in groups for i in by_group[group]],dtype=np.int32)
 return (*result,ids,list(materials))
if __name__=='__main__':
 path,folder=sys.argv[1:];d=Path(folder);d.mkdir(exist_ok=True,parents=True)
 v,f,g,h,mat,names=load(path,True)
 np.savez(d/'mesh.npz',v=v,f=f,material=mat,materials=np.asarray(names),offsets=np.cumsum([0]+list(map(len,g.values()))))
 info={'path':path,'hash':h,'bounds':[v.min(0).tolist(),v.max(0).tolist()],'groups':list(g)}
 (d/'input.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 with open(d/'bounds.txt','w') as file:
  for i,(name,faces) in enumerate(g.items()):
   a=v[np.array(faces).flatten()]
   print(i,name,len(faces),*np.r_[a.min(0),a.max(0)].round(3),file=file)
 log(f'{folder} 解析原包成功。OBJ SHA256 {h}，{len(v)} 顶点，{len(f)} 三角面，{len(g)} 组。分组与边界见 bounds.txt。')
