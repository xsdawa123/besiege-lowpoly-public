from pathlib import Path
import bpy as b,json,sys
from mathutils import Vector
root=Path('D:/IS3Lab01')
d=root/sys.argv[-1]
dst=root/'结果/随动炮盾挡板'
s=b.context.scene
labels=json.loads((d/'model/units.json').read_text(encoding='utf8'))
col={}
def group(key,parent=None):
 if key not in col:
  c=col[key]=b.data.collections.new(key)
  (parent or s.collection).children.link(c)
 return col[key]
def place(ob,c):
 for k in list(ob.users_collection):k.objects.unlink(ob)
 c.objects.link(ob)
for lab in labels:
 n=lab['node'];ob=b.data.objects.get(n);assert ob and ob.type=='MESH',n
 k=lab['zone'];u=k[1:]
 if u in ['wheels','arms','track']:
  par=group('03  左侧行走机构' if k[0]=='L' else '04  右侧行走机构')
  target=group(('左' if k[0]=='L' else '右')+dict(track='假履带 · 直边锁定',wheels='车轮',arms='悬挂')[u],par)
 elif lab['layer']=='upper':
  par=group('02  炮塔')
  if k in ('root','tube'):
   branch=group('随动炮盾与炮管',par)
   target=group('炮管' if k=='tube' else ('单侧带孔挡板' if 134<=int(n[-3:])<=137 else '曲面炮盾主体'),branch)
  else:target=group('上护板' if k=='lip' else '顶部附件' if k in ('ant','lids','mg','roof mg') else '炮塔主体',par)
 else:
  par=group('01  车体')
  target=group('车首与主甲' if any(v in k for v in ('bow','bel','deck')) else '外部附件',par)
 place(ob,target)
 ob.name=n+'  '+k;ob['source_key']=n;ob['skin_type']=lab['kind'];ob['thickness']=10
 if u=='track':ob['straight_track']=True
# Assign the plate to the gun group without inventing a mechanical pivot.
assembly=b.data.objects.new('炮盾与炮管 · 整组选择',None)
assembly.empty_display_size=.08
col['随动炮盾与炮管'].objects.link(assembly)
for ob in list(col['随动炮盾与炮管'].all_objects):
 if ob.type=='MESH':ob.parent=assembly
s.camera.name='单侧挡板局部'
place(s.camera,group('05  相机'))
from mathutils import Matrix
cam=s.camera.copy();cam.data=s.camera.data.copy();cam.name='整车'
group('05  相机').objects.link(cam)
shot=json.loads((root/'plate17/zoom/cameras.json').read_text(encoding='utf8'))['shots'][-1]
rot=Matrix(((1,0,0,0),(0,0,-1,0),(0,1,0,0),(0,0,0,1)))
cam.matrix_world=rot@Matrix([shot[j]+[int(j=='eye')] for j in ['right','up','out','eye']]).transposed()
cam.data.lens=shot['lens'];cam.data.clip_end=100
s.camera=cam
b.ops.object.select_all(action='DESELECT')
b.context.view_layer.objects.active=None
for a in b.context.screen.areas:
 if a.type=='VIEW_3D':
  sp=a.spaces.active;sp.overlay.show_overlays=False;sp.shading.type='SOLID';sp.shading.color_type='SINGLE';sp.shading.single_color=(.42,.52,.388)
  sp.shading.show_cavity=True;sp.shading.cavity_type='BOTH'
  r=sp.region_3d;r.view_perspective='PERSP';r.view_rotation=s.camera.rotation_euler.to_quaternion();r.view_location=Vector((0,-.92,1.22));r.view_distance=12.3
s.render.filepath='//IS3.png'
assert len([o for o in s.objects if o.type=='MESH'])==150
b.ops.wm.save_as_mainfile(filepath=str(dst/'IS-3.blend'))
