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

from check13 import parts
aa,ka,old=check('fit12');bb,kb,new=check('fit17')
assert aa==bb
print(kb,Counter(k for k,h in (old-new).elements()),Counter(k for k,h in (new-old).elements()))
p=Path('结果/随动炮盾挡板')
d=Path('fit17/model')
ms=parts(d)
assert len(ms)==150
for i in range(134,138):
 u=ms[i][1]
 assert tr.boolean.intersection([u,ms[134+(i-133)%4][1]]).volume>0
 for k,v in ms[:130]:
  if (u.bounds[0]<v.bounds[1]).all() and (u.bounds[1]>v.bounds[0]).all():assert tr.boolean.intersection([u,v]).volume<1e-10
report=dict(skins=kb,tracks={k:len(v) for k,v in bb.items()},plate_nodes=['part_%03d'%i for i in range(134,138)],before=main('fit12/model'),after=main(d))
for name,mesh in [('source',model(66)),('new',sub(d))]:
 x,y=np.meshgrid(np.arange(325.25,414,.5),np.arange(1750.25,1840,.5))
 o=np.c_[x.ravel(),y.ravel(),np.full(x.size,2600)]*.001
 z=cast(engine(mesh),o,np.tile([0.,0.,-1],(len(o),1)))[:,2].reshape(x.shape)
 gap=~np.isfinite(z)
 assert gap[np.hypot(x-369,y-1795)<34].all()
 report[name+'_hole']=dict(center_mm=[x[gap].mean(),y[gap].mean()],area_mm2=gap.sum().item()*.25,width_mm=np.ptp(x[gap])+.5,height_mm=np.ptp(y[gap])+.5)
print(report)
save(p/'检测.json',report)
shutil.copy2(d/'all.glb',p/'IS-3.glb')
shutil.copy2('plate17/zoom940.png',p/'装车同机位.png')
shutil.copy2('plate17/isolated/zoom940.png',p/'独立炮盾同机位.png')
shutil.copy2('plate17/zoom/2/6.png',p/'整车.png')
pic=Image.open('plate17/isolated/zoom450.png').crop((0,0,1358,51+2*274))
pic.paste(Image.open('plate17/zoom450.png').crop((0,51,1358,51+274)),(0,51+274))
pic.save(p/'挡板对比.png')
