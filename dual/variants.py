from build import build
from frame import *
import trimesh as tr
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from logbook import log
def meshes(d):
 s=tr.load(d/'all.glb',force='scene')
 return [s.geometry[s.graph[n][1]].vertices for n in sorted(s.graph.nodes_geometry)]
def test(src,base,key,root):
 v,g=get(src);order=list(json.loads(P(key+'.json').read_text()));ms=meshes(base)
 rng=np.random.default_rng(331)
 shuffled={n:g[n] for n in rng.permutation(list(g))}
 report={}
 def trial(k,data,T=np.eye(4),target=None,reject=False):
  d=root/k;put(d/'src',data,shuffled)
  try:meta=build(d/'src',d,key)
  except ValueError as e:
   if not reject:raise
   report[k]='rejected '+str(e);return
  assert not reject,k
  out=meshes(d)
  errs=[float(cKDTree(move(a,T if target is None or j in target else np.eye(4))).query(b)[0].max()) for j,(a,b) in enumerate(zip(ms,out,strict=True))]
  topo=json.loads((d/'topology.json').read_text())
  assert max(errs)<1e-4 and topo['shells']==1 and topo['water'] and topo['volume']>0 and topo['count']<150,(k,max(errs),topo)
  report[k]=max(errs)
  if k=='order':assert meta['sha']==json.loads((base/'seal.json').read_text())['sha']
 trial('order',v)
 T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',[.18,-.31,.09]).as_matrix()*1.17;T[:3,3]=[.53,-.26,.24]
 trial('global',move(v,T),T)
 if key=='hstv':
  for i in [53,54,15]:
   idx=np.unique(g[order[i]]);p=v[idx].mean(0);T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(rng.normal(size=3)*.027).as_matrix()
   T[:3,3]=p-T[:3,:3]@p+rng.uniform(-.006,.006,3)
   w=v.copy();w[idx]=move(w[idx],T)
   trial('local'+str(i),w,T,json.loads((base/'seal.json').read_text())['bound'][str(i)])
  w=v.copy();w[idx,1]*=1.12;trial('warp',w,reject=True)
  w=v.copy();w[np.unique(g[order[1]]),0]+=.02;trial('unknown',w,reject=True)
  w=v.copy();w[np.unique(g[order[1]])[1],0]+=.025;trial('single',w,reject=True)
 (root/'tests.json').write_text(json.dumps(report,indent=2));log(key+' 变体 '+str(report))
if __name__=='__main__':test(P(sys.argv[1]),P(sys.argv[2]),sys.argv[3],P(sys.argv[4]))
