from frame import *
import geometry,runpy
def build(src,d,key):
 d=P(d);d.mkdir(exist_ok=True,parents=True)
 t,changes=prepare(src,key,d/'normal')
 names=json.loads((d/'normal/input.json').read_text())['groups']
 allowed={i for i,n in enumerate(names) if '#wheel_' in n and '_top_' not in n} if key=='hstv' else {80}
 if key=='hstv':allowed.update([53,54,15])
 if set(changes)-allowed:raise ValueError('Review unmapped group '+str(list(changes)))
 bound={}
 def bind(scene,i,start):
  bound[i]=list(range(start,len(scene.items)))
  if i in changes:
   for j in bound[i]:scene.items[j].apply_transform(changes[i])
 def save(s):
  for m in s.items:m.apply_transform(t)
  return original(s,d)
 original=geometry.Scene.save
 if key=='hstv':
  old=sys.argv;sys.argv=['plan.py',str(d),str(d/'normal')]
  try:runpy.run_path('plan.py',init_globals={'bind':bind,'save':save})
  finally:sys.argv=old
 else:
  import type10
  geometry.Scene.save=lambda s,d:save(s)
  try:type10.generate(d/'normal',d)
  finally:geometry.Scene.save=original
 meta={'matrix':t.tolist(),'local':{i:u.tolist() for i,u in changes.items()},'bound':bound,'sha':hashlib.sha256((d/'all.glb').read_bytes()).hexdigest()}
 (d/'seal.json').write_text(json.dumps(meta,indent=1))
 return meta
if __name__=='__main__':build(*sys.argv[1:])
