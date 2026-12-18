import numpy as np,json,trimesh as tr
from pathlib import Path
from collections import defaultdict
from itertools import product
from hashlib import sha256
from xml.etree import ElementTree as ET
src=Path('IS-3_150_R3.bsg');d=src.with_suffix('')
def read(p):return json.loads(p.read_text(encoding='utf8'))
r=read(src.with_suffix('.geometry.json'))
b=ET.parse(src).find('Blocks');types=[int(u.get('id')) for u in b]
assert types.count(35)==1 and types[1]==35 and types.count(73)==150 and not types.count(9)
assert not r['unknown'] and not r['solid_overlaps']
assert all(u.get('guid')==r['blocks'][str(k)]['guid'] for k,u in enumerate(b) if types[k] not in (71,72))
info=read(d/'summary.json')
assert sha256(src.read_bytes()).hexdigest()==info['sha256']==next(iter(read(Path('unity19final/report.json'))['sources'].values()))
assert info['watertight'] and info['shells']==1 and info['track_outer_m']==0
for f in ('x1','x2'):
 checks=read(d/f/'results.json')['checks'];assert len(checks)==len(read(Path("../fit17/interfaces.json"))) and not any(a['flags'] for a in checks)
pairs=defaultdict(set)
for i,j,*_ in r['source_to_target']:pairs[i].add(j)
assert set(pairs)=={1,len(b)-1} and pairs[1]=={0} and types[-1]==7 and pairs[len(b)-1]=={i for i,n in enumerate(types) if n in (0,35,73)}
assert all(r['shapes'][int(k)]['block']==len(b)-1 for k in r['ambiguous'])
shapes=r['shapes']
a=[u for u in shapes if u['role']=='source' and types[u['block']]==73]
t=[u for u in shapes if u['role']=='target']
assert len(a)==595 and len(t)==597
p=np.array([u['center'] for u in t]);w=np.array([u['half'] for u in t]);R=np.array([u['axes'] for u in t]);gaps=[]
for u in a:
 gap=np.linalg.norm(np.maximum(abs(np.einsum('ij,ijk->ik',p-u['center'],R))-w,0),axis=1)-u['radius']
 gaps.append(min(v for j,v in enumerate(gap) if t[j]['block']!=u['block']))
print('minimum active skin gap',min(gaps))
assert min(gaps)>.0001
scene=tr.load(d/'back.glb',force='scene')
def part(i):
 m,k=scene.graph['part_%03d'%i];return scene.geometry[k].copy().apply_transform(m)
body=part(56).convex_hull
for i in (0,1):
 a=r['blocks'][str(i)]
 v=np.load('vis%d.npy'%a['id'])*a['scale']+a['p']
 u=next(u for u in t if u['block']==i)
 corners=np.array(u['center'])+np.array(list(product([-1,1],repeat=3)))*u['half']
 guard=tr.convex.convex_hull(np.vstack([corners,v])/2.5)
 out=tr.boolean.difference([guard,body],engine='manifold')
 print('envelope',i,len(v),out.volume)
 assert not len(out.faces)
line=[s['center'] for s in shapes if s['block']==len(b)-1]
assert len(line)==2
m=body
assert np.max(np.array(line)/2.5@m.face_normals.T-(m.face_normals*m.triangles[:,0]).sum(1))<-.01
print('OK',info['sha256'])
