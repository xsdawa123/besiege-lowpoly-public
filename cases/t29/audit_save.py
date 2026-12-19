from pathlib import Path
from collections import Counter,defaultdict
import trimesh as tr,numpy as np
from itertools import product
from hybridfit.codec import load,read_bsg,sample,dump
import xml.etree.ElementTree as ET
from hashlib import sha256
p=Path('deliver/T29_150_V18.bsg')
b=ET.parse(p).find('Blocks');types=[int(u.get('id')) for u in b]
assert Counter(types)=={71:600,72:600,73:150,35:1,0:1,7:1}
assert len(set(u.get('guid') for u in b))==len(b)
assert types[:2]==[0,35] and types[-1]==7
r=load(p.with_suffix('.geometry.json'))
assert not r['unknown'] and not r['solid_overlaps']
assert all(u.get('guid')==r['blocks'][str(k)]['guid'] for k,u in enumerate(b) if types[k] not in (71,72))
pairs=defaultdict(set)
for i,j,*_ in r['source_to_target']:pairs[i].add(j)
assert set(pairs)=={1,len(b)-1} and pairs[1]=={0} and pairs[len(b)-1]=={i for i,n in enumerate(types) if n in (0,35,73)}
assert all(r['shapes'][int(k)]['block']==len(b)-1 for k in r['ambiguous'])
sh=r['shapes'];t=[s for s in sh if s['role']=='target']
a=[s for s in sh if s['role']=='source' and types[s['block']]==73]
assert len(a)==600 and len(t)==602
P=np.array([u['center'] for u in t]);w=np.array([u['half'] for u in t]);R=np.array([u['axes'] for u in t])
gaps=[]
for u in a:
 d=np.linalg.norm(np.maximum(abs(np.einsum('ij,ijk->ik',P-u['center'],R))-w,0),axis=1)-u['radius']
 gaps.append(min(v for j,v in enumerate(d) if t[j]['block']!=u['block']))
print('passive minimum gap',min(gaps),'steel endpoints',[(sh[int(k)]['name'],len(v),1 in v) for k,v in r['ambiguous'].items()])
assert min(gaps)>.0001
mesh=[]
for guid,sp in read_bsg(p):
 assert sp.thickness==10
 m=sample(sp,4)
 if m.volume<0:m.invert()
 assert m.is_volume
 mesh.append(m)
assert len(mesh)==150
whole=tr.boolean.union(mesh,engine='manifold')
assert whole.is_volume and len(whole.split(only_watertight=False))==1
for i in [0,1]:
 block=r['blocks'][str(i)]
 v=np.load('deliver/vis%d.npy'%block['id'])*block['scale']+block['p']
 q=next(u for u in t if u['block']==i)
 corners=np.array(q['center'])+np.array(list(product([-1,1],repeat=3)))*q['half']
 guard=tr.convex.convex_hull(np.vstack([corners,v])/4)
 out=tr.boolean.difference([guard,whole],engine='manifold')
 print('envelope',block['id'],len(out.faces),out.volume)
 assert not len(out.faces)
line=[s['center'] for s in sh if s['block']==len(b)-1]
assert len(line)==2
guard=tr.convex.convex_hull(np.vstack([np.array(pt)+np.array(list(product([-.01,.01],repeat=3))) for pt in line])/4)
assert not len(tr.boolean.difference([guard,whole],engine='manifold').faces)
check=load('deliver/unity/report.json');digest=sha256(p.read_bytes()).hexdigest()
assert check['sources'][p.name]==digest
result=dict(sha256=digest,counts=dict(Counter(types)),hull_ballast=1,active_skin_hits=0,min_gap=float(min(gaps)),steel_coverage=150,watertight=True,visible_support_outside=False,unity=check['max_distance'])
print(result);dump(p.with_suffix('.audit.json'),result)
