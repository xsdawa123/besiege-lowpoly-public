from mesh import *
import trimesh as tr
from hybridfit.tracks import verify
from parts import partition
from collections import Counter
for d in map(Path,['trial6','D:/B57Lab01/straightCheck']):
 p=d/'model/all.glb';s=tr.load(p,force='scene')
 rows,ids=partition(d/'inventory',d/'plan.json')
 gg={n:s.geometry[s.graph[n][1]].copy().apply_transform(s.graph[n][0]) for n in s.graph.nodes_geometry}
 a=verify(d,rows,ids,gg,p)
 print(d,{k:len(v) for k,v in a.items()})
 if d.name!='trial6':continue
 old=tr.load('v1/all.glb',force='scene')
 q,ii=partition(d/'inventory',Path('v1/plan.json'))
 assert a==verify(d,q,ii,{n:old.geometry[old.graph[n][1]] for n in old.graph.nodes_geometry},Path('v1/all.glb'))
 labels=read(p.with_name('units.json'));print(Counter(x['kind'] for x in labels))
 data=read(p.with_name('skins.json'))['records']
 print(Counter(x['spec']['thickness'] for x in data.values()))
 for k,r in enumerate(rows):
  if r['name'].split()[0] in ['Lwheels','Rwheels']:assert len(r['units'])==11 and all(data[j]['kind']=='circle' for j in r['units'])
 print(np.mean(read(d/'views/model/autoI34295.json')['views']))
