# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys,json,hashlib
from pathlib import Path
import numpy as np
from logbook import log
sys.path.insert(0,str(Path('cases').resolve()))
from type10 import generate
base=Path(sys.argv[1]);src=base/'input'
a=np.load(src/'mesh.npz');info=json.loads((src/'input.json').read_text())
g=[a['f'][i:j] for i,j in zip(a['offsets'],a['offsets'][1:])]
def test(label,data,ids):
 d=Path('work')/label;d.mkdir(exist_ok=True)
 (d/'input.json').write_text(json.dumps({'groups':[info['groups'][i] for i in ids]}))
 np.savez(d/'mesh.npz',v=data,f=np.vstack([g[i] for i in ids]),offsets=np.cumsum([0]+[len(g[i]) for i in ids]))
 generate(d,d)
 same=hashlib.sha256((d/'all.glb').read_bytes()).digest()==hashlib.sha256((base/'all.glb').read_bytes()).digest()
 print(label,same)
 return same
ids=np.random.default_rng(315).permutation(len(g))
assert test('order',a['v'],ids)
v=a['v'].copy();index=np.unique(g[80]);v[index,2]+=.025
assert not test('move',v,ids)
import trimesh as tr
def centers(folder):return np.array([v.centroid for v in tr.load('work/'+folder+'/all.glb',force='scene').geometry.values()])
delta=centers('move')-centers('order');mask=np.linalg.norm(delta,axis=1)>1e-4
print(delta[mask])
assert mask.sum()==1 and abs(delta[mask][0,2]-.025)<1e-5
log('11 变化测试。随机重排100组，输出字节一致。改变原包副本单个轮组位置0.025，仅一个圆柱等量移动。此项验证输入依赖，未证明跨车型生成。')
