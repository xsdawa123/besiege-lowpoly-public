# Besiege LowPoly | xsd | T29 exterior case
from hybridfit.codec import load,read_bsg,sample,dump
from hybridfit.tracks import fingerprint
import xml.etree.ElementTree as ET
import numpy as np, trimesh as tr
from pathlib import Path
from collections import Counter
import sys
def baseline(f):
 a=tr.load(f/'all.glb',force='scene',process=False);rows=load(f/'plan.json')
 return {str(i):fingerprint([a.geometry[k] for k in rows[i]['units']]) for i in (20,24)}
v=Path(sys.argv[1])
base=baseline(v)
lock=Path('track-baseline.json')
if lock.exists():assert base==load(lock)
else:print('No earlier fingerprint available. Inspect the two loops separately.')
M=load(v/'skins.json');sc=tr.Scene()
xml=v/'skins.blocks.xml'
ids=Counter(x.get('id') for x in ET.parse(xml).iter('Block'))
print(ids,flush=True)
diff=[]
for key,(_,spec) in zip(M['records'],read_bsg(xml),strict=True):
 assert spec.thickness==10
 m=sample(spec,M['game_units_per_source'])
 if m.volume<0:m.invert()
 assert m.is_volume,key
 sc.add_geometry(m,node_name=key,geom_name=key)
 diff.append(float(np.max(abs(np.array(spec.nodes)-np.array(M['records'][key]['spec']['nodes'])))))
print(len(diff),max(diff),flush=True)
sc.export(str(v/'readback.glb'))
u=tr.boolean.union(list(sc.geometry.values()), engine='manifold')
summary=dict(ids=dict(ids),parts=len(diff),thickness=10,track_prisms={k:len(q) for k,q in base.items()},max_node_delta=max(diff),volume=u.volume,watertight=u.is_watertight,shells=len(u.split(only_watertight=False)))
print(summary)
dump(v/'readback.json',summary)


if len(diff)!=150 or ids['73']!=150 or summary['shells']!=1 or not summary['watertight']:
 raise ValueError(summary)
