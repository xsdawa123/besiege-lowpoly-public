from mesh import *
from interfaces import project,compare
from hybridfit.codec import sample,Spec
import trimesh as tr
d=tr.load('v4/all.glb',force='scene')
groups=read('plan.json');keys=list(read('notes.json'));reg=read('interfaces.json')[6]
u=set(sum([groups[i]['units'] for i in reg['parts']],[]))-set(groups[keys.index('cable')]['units'])
t=np.concatenate([d.geometry[k].triangles for k in u])
data=[]
for j in [1,2]:
 cfg=read('interfaces.json')[6];cfg['step']/=j;cfg['size']=[300*j,68*j]
 data.append((cfg,np.load('v4/gate/x%d/6.npz'%j)['src'][:68*j],project(t,cfg)))
def test(vals):
 x,y,z,X,Y,Z,t,T=vals
 ctrl=[[[[8,1482,z],[1020,1546,-2546],[1020,1546,-2433],[8,1528,-2510]],[[x,y,Z],None,[450,1523,-2524],None]],[[[75,1502,t],[-1060,1540,-2550],[-1060,1540,-2478],[75,1514,-2487]],[[-X,Y,T],None,[-415,1530,-2497],None]]]
 tri=[]
 for q,m in ctrl:
  q=np.array(q)*.0025;mid=(q+np.roll(q,-1,axis=0))/2
  mid[[0,2]]=np.array(m)[[0,2]]*.0025 if False else np.array([m[0],m[2]])*.0025
  spec=Spec(q,mid,pos=q[0],scale=[.01475]*3,thickness=10.)
  mesh=sample(spec,2.5)
  if not mesh.is_volume:return 1e9
  tri.extend(mesh.triangles)
 score=0
 for i,(cfg,a,b) in enumerate(data):
  r,_=compare(a,np.maximum(project(np.array(tri),cfg),b),cfg)
  score+=(r['high']+r['deep'])/(i+1)**2+sum(max(box[2]-box[0],box[3]-box[1])/(i+1)*120 for box in r['loss_boxes']+r['fill_boxes'])
  if score>3000:return score+10000
 return score
rng=np.random.default_rng(542)
best=[322,1505,-2641,348,1516,-2752,-2690,-2674];s=test(best);print(s,flush=True)
for i in range(280):
 a=np.rint(best+rng.normal(size=8)*[18,9,24,25,5,15,8,9]).astype(int)
 h=test(a)
 if h<s:best=a;s=h;print(s,best,flush=True)
 if s<2900:break
