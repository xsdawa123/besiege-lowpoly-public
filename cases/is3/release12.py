from accuracy import *
from collections import Counter
from hybridfit.tracks import verify
from parts import partition
import shutil,hashlib
from PIL import Image
def check(d):
 p=Path(d)/'model/all.glb';scene=tr.load(p,force='scene');rows,ids=partition(Path(d)/'inventory',Path(d)/'plan.json')
 gg={n:scene.geometry[scene.graph[n][1]].copy().apply_transform(scene.graph[n][0]) for n in scene.graph.nodes_geometry}
 a=verify(Path(d),rows,ids,gg,p)
 labels=read(p.with_name('units.json'))
 data=read(p.with_name('skins.json'))['records']
 assert all(j['spec']['thickness']==10 for j in data.values())
 return a,Counter([j['kind'] for j in labels]),Counter([(l['zone'],hashlib.sha256(np.unique(gg[l['node']].vertices.astype('f'),axis=0).tobytes()).hexdigest()) for l in labels])
aa,ka,old=check('trial6');bb,kb,new=check('fit12')
assert aa==bb
print(kb,Counter(k for k,h in (old-new).elements()),Counter(k for k,h in (new-old).elements()))
assert sum((old-new).values())==5
z=np.arange(2130,2585,5);ang=np.arange(0,360,2)
a=polar(m,z,ang)
b,c=[polar(sub(path),z,ang) for path in ['trial6/model','fit12/model']]
mask=np.isfinite(a+b+c)
report=dict(before=main('trial6/model'),after=main('fit12/model'),common_samples=int(mask.sum()),common_mae=[float(abs(y-a)[mask].mean()) for y in (b,c)],parts=kb)
for r in read('fit12/plan.json'):
 if r['name'].startswith('root '):
  assert len(r['units'])==4
  for n in r['units']:assert read('fit12/model/skins.json')['records'][n]['kind']=='coons'
print(report)
out=Path('结果/曲面炮根');out.mkdir(exist_ok=True)
save(out/'检测.json',report)
shutil.copy2('fit12/model/all.glb',out/'IS-3.glb')
shutil.copy2('root12/zoom940.png',out/'六向对比.png')
shutil.copy2('root12/zoom/2/6.png',out/'整车.png')
im=Image.open('root12/zoom450.png');im.crop((0,0,im.width,51+2*274)).save(out/'炮根对比.png')
