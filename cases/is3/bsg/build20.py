# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from export17 import *
from hybridfit.codec import entry,sample
import trimesh as tr
import best19 as opt
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
base_dir=Path('IS-3_150_R3')
records=load(base_dir/'skins.json')['records']
plan=load(base_dir/'plan.json')
cfg=list(map(int,sys.argv[2]));opt.cfg=cfg
raw=np.load(sys.argv[3]);x=raw[:96].reshape(-1,4,8,3)
pts=opt.reorder(opt.base+x*opt.sd)[0]
p,n=opt.grid(raw)
for j,qm in enumerate(pts):
 for side in [1,-1]:
  i=(101 if side==1 else 111)+2*j
  k=names[i]
  q,m=np.split(qm*[side,1,1]*.0025,2)
  sp=Spec(q,m,pos=q[0],scale=[(34+6*raw[96+j])*.00025]*3,thickness=10.)
  records[k]=entry(sp,'coons',[k])
  assert records[k]['grid']==[5,5],(k,records[k]['grid'])
  u=checked(sp);a,b=u.grid()
  g=u.machine(a+side*b*10)*400*[side,1,1]
  worst=abs(np.rot90(g,-cfg[j])-p[0,j]).max()
  assert worst<.01,worst
from panel20 import roof
records[names[128]]=entry(roof(),'coons',[names[128]])
dump(out/'cfg.json',cfg)
err=write_records(out,records,2.5)
dump(out/'plan.json',plan)
write(out.with_suffix('.bsg'),out/'skins.blocks.xml',[0,1.971,-3.78],[3.88,.70,9.85],([0,2.2,-2.7],[0,2.2,6.22],55))
scene=tr.Scene()
for i,(_,sp) in enumerate(read_bsg(out.with_suffix('.bsg'))):
 m=sample(sp,2.5)
 if m.volume<0:m.invert()
 scene.add_geometry(m,geom_name=names[i],node_name=names[i])
scene.export(str(out/'back.glb'))
print(err)
