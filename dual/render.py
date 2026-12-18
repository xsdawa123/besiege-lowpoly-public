from pathlib import Path
import sys
import bpy as b,mathutils as m
src,folder=sys.argv[sys.argv.index('--')+1:];d=Path(folder).resolve()
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
s.world=b.data.worlds.new('Workshop');s.world.color=(.68,.706,.73)
s.render.engine='BLENDER_WORKBENCH'
sh=s.display.shading;sh.color_type='SINGLE';sh.single_color=(.46,.54,.39);sh.show_cavity=True;sh.cavity_type='BOTH';sh.show_object_outline=True;sh.object_outline_color=(.22,.24,.22)
s.render.resolution_percentage=100;s.render.resolution_x=840;s.render.resolution_y=480
b.ops.object.camera_add();cam=b.context.object;s.camera=cam
def view(eye,target,lens):
 cam.location=m.Vector(eye);cam.rotation_euler=(m.Vector(target)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens
cams=[((7,-10,5),(0,-.95,1.12),44),((-4,-3,3.3),(0,0,1.55),50),((4,-3,1.05),(0,0,1.5),48),((-6,7,4),(0,.65,1.2),40),((0,0,10),(0,-.6,1),21),((3,-5,2.6),(0,-2,1),42)]
if src=='raw':
 import numpy as np
 a=np.load(d/'mesh.npz');v=a['v'][:,[0,2,1]];v[:,1]*=-1
 mesh=b.data.meshes.new('raw');mesh.from_pydata(v.tolist(),[],a['f'].tolist());mesh.update()
 s.collection.objects.link(b.data.objects.new('source',mesh))
else:
 b.ops.import_scene.gltf(filepath=str(Path(src).resolve()))
for i,c in enumerate(cams):
 view(*c);s.render.filepath=str(d/f'cam{i}.png');b.ops.render.render(write_still=True)
if (d/'units.json').exists():
 import json
 units=json.loads((d/'units.json').read_text())
 groups={}
 for ob in list(s.objects):
  if ob.type!='MESH':continue
  item=units[int(ob.name.split('_')[1].split('.')[0])]
  key=item['layer']+'_'+item['zone']
  if key not in groups:
   groups[key]=b.data.collections.new(key);s.collection.children.link(groups[key])
  for g in list(ob.users_collection):g.objects.unlink(ob)
  groups[key].objects.link(ob)
  ob.color=[(.23,.3,.18,1),(.06,.077,.07,1),(.14,.18,.125,1),(.07,.17,.18,1),(.32,.375,.24,1)][item['color']]
 sh.color_type='OBJECT';view(*cams[0])
 for a in b.context.screen.areas:
  if a.type=='VIEW_3D':
   a.spaces.active.region_3d.view_perspective='CAMERA';a.spaces.active.shading.color_type='OBJECT'
 b.ops.wm.save_as_mainfile(filepath=str(d/'candidate.blend'))
