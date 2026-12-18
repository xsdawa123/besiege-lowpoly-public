from export17 import *
from hybridfit.codec import sample
from hybridfit.ray import engine,cast
import trimesh as tr,interfaces
src=Path(sys.argv[1]+'.bsg');d=src.with_suffix('')
b=ET.parse(src).find('Blocks')
byid={x.get('guid'):x for x in b}
assert len(b)==len(byid) and Counter(int(x.get('id')) for x in b)=={0:1,35:1,7:1,71:595,72:595,73:150}
def val(x,k):return x.find("Data/*[@key='"+k+"']").text
used=[]
samples=list(read_bsg(src))
by={};scene=tr.Scene()
changed=[];outer=[]
baseline=load('IS-3_150/skins.json')['records']
for i,(guid,sp) in enumerate(samples):
 edges=val(byid[guid],'edges').split('|')
 nodes=[val(byid[e],'start') for e in edges]
 assert [val(byid[e],'end') for e in edges]==nodes[1:]+nodes[:1] and sp.thickness==10
 used+=edges+nodes
 name=names[i];a=meta['records'][name];ref=Spec(**baseline[name]['spec'])
 m=sample(sp,2.5);old=sample(ref,2.5)
 if not np.array_equal(m.vertices,old.vertices):
  changed.append(i)
  assert i in (65,69,70,79,83,84) or i in range(101,109) or i in range(111,119) or not (101<=i<=149)
 if labels[i]['zone'].endswith('track'):
  from scipy.spatial import cKDTree
  assert a['kind']=='prism4' and sp.mask==0 and all(e.straight for e in checked(sp).edges)
  p=old.vertices[abs(old.vertices[:,0])>1.58]
  outer.append(float(cKDTree(m.vertices).query(p)[0].max()))
 if m.volume<0:m.invert()
 by[name]=m;scene.add_geometry(m,geom_name=name,node_name=name)
assert len(set(used))==len(used)==1190 and len(outer)==22 and max(outer)<.00001
scene.export(str(d/'back.glb'))
print('changed',changed,'track',max(outer),'bad',[(n,v.volume) for n,v in by.items() if not v.is_volume],flush=True)
for k,u in list(by.items()):
 if not u.is_volume:
  tri=u.copy();tri.merge_vertices(digits_vertex=5);tri.update_faces(tri.nondegenerate_faces());tri.remove_unreferenced_vertices()
  assert tri.is_volume,k
  by[k]=tri
tri=by['part_061'].copy()
tri.merge_vertices(digits_vertex=5);tri.update_faces(tri.nondegenerate_faces());tri.remove_unreferenced_vertices()
assert tri.is_volume
by['part_061']=tri
for j in range(134,138):
 for i in [101,103,105,107,111,113,115,117]:
  inter=tr.boolean.intersection([by[names[i]],by[names[j]]])
  if inter.volume>0:print('shield intersect',i,j,inter.volume,inter.bounds)
union=tr.boolean.union(list(by.values()),engine='manifold',check_volume=False)
shells=union.split(only_watertight=False)
print('voids',[(u.bounds.round(3).tolist(),u.volume) for u in shells if u.volume<0])
print('union',union.is_watertight,len(shells),sorted([s.volume for s in shells],reverse=True)[:6],flush=True)
plan=load(d/'plan.json')
mesh=tr.util.concatenate([by[n] for a in plan if a['name'].split()[0]=='root' for n in a['units']])
x,y=np.meshgrid(np.arange(325.25,414,.5),np.arange(1750.25,1840,.5))
o=np.c_[x.ravel(),y.ravel(),np.full(x.size,2600)]*.001
z=cast(engine(mesh),o,np.tile([0.,0.,-1],(len(o),1)))[:,2].reshape(x.shape)
gap=~np.isfinite(z)
hole=[float(np.ptp(x[gap])+.5),float(np.ptp(y[gap])+.5)]
assert gap[np.hypot(x-369,y-1795)<34].all() and hole==[72.,71.]
theta,r=np.meshgrid(np.deg2rad(np.arange(0,360,.5)),np.arange(.111,.161,.001))
o=np.c_[(r*np.cos(theta)).ravel(),(1.796+r*np.sin(theta)).ravel(),np.full(theta.size,2.85)]
p=cast(engine(mesh),o,np.tile([0.,0.,-1],(len(o),1)))[:,2]
assert np.isfinite(p).all() and p.min()>2.54
print('shield',hole,'root',len(o),p.min(),flush=True)
for k in set(i for a in load('../fit17/interfaces.json') for i in a['parts']):
 orig=np.load(folder/'gate'/f'{k}.npz')['src'];dst=np.concatenate([by[n].triangles for n in plan[k]['units']]) if plan[k]['units'] else np.empty((0,3,3));np.savez(d/f'{k}.npz',src=orig,dst=dst)
for c,f in [(Path('../fit17/interfaces.json'),'x1'),(folder/'gate/fine.json','x2')]:
 interfaces.run(d,c,d/f)
 checks=load(d/f/'results.json')['checks'];print(f,len(checks),[a['flags'] for a in checks if a['flags']])
dump(d/'summary.json',dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),watertight=bool(union.is_watertight),shells=len(shells),changed=changed,track_outer_m=max(outer),shield_mm=hole,root_rays=len(o)))
