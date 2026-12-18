import UnityPy,sys,collections
from pathlib import Path
root=Path(r'E:\SteamLibrary\steamapps\common\Besiege\Besiege_Data')
if len(sys.argv)>2:root=Path(sys.argv[2])
e=UnityPy.load(str(root/'level0'))
gos={o.path_id:o.read() for o in e.objects if o.type.name=='GameObject'}
ts={o.path_id:o.read() for o in e.objects if o.type.name=='Transform'}
def walk(i,d=0):
 g=gos[i];t=ts[g.m_Component[0][-1].path_id]
 yield g,t,d
 for x in t.m_Children:yield from walk(ts[x.path_id].m_GameObject.path_id,d+1)
import numpy as np,json,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
ids={0:5258,57:9053,46:6781,12:4238,2:6762,7:9789,9:9986,11:8182,17:4089,18:9060,28:6386,29:7737,35:2495,39:7580,45:7995,56:5468,58:7805,66:4107,70:5436,73:6805}
def xyz(v):return np.array([v.x,v.y,v.z])
def rot(q):return Rotation.from_quat(q).as_matrix()
def vec(x):return np.array([float(x.get(k)) for k in 'xyz'])
def arr(a):return np.round(a,8).tolist()
B=ET.parse(sys.argv[1]).find('Blocks')
ix={b.get('guid'):i for i,b in enumerate(B)}
def pos(b):return vec(b.find('Transform/Position'))
def val(b,k):return b.findtext("Data/*[@key='"+k+"']")
def nodes(b):
 return list(dict.fromkeys(ix[val(B[ix[g]],k)] for g in val(b,'edges').split('|') for k in ('start','end')))
blocks={};shapes=[];geom=[]
for i,b in enumerate(B):
 n=int(b.get('id'));p=pos(b);s=vec(b.find('Transform/Scale'));r=rot([float(b.find('Transform/Rotation').get(k)) for k in 'xyzw'])
 if n in [71,72]:continue
 a=blocks[i]=dict(id=n,guid=b.get('guid'),p=arr(p),scale=arr(s),rotation=arr(r),mass=val(b,'bmt-custom-mass') or val(b,'bmt-mass'))
 if n not in ids:a['unsupported']=True;continue
 a['name']=gos[ids[n]].m_Name
 N=nodes(b) if n==73 else []
 if n==73:a['hasColliders']=val(b,'bmt-hasColliders')
 if N:a['nodes']={j:arr(pos(B[j])) for j in N}
 ends={}
 if n in [7,9,45]:
  for tag,key in zip('AB',['start-position','end-position']):
   ends[tag]=p+r@(s*np.array([float(x.text) for x in b.find("Data/*[@key='"+key+"']")]))
  a['ends']={k:arr(v) for k,v in ends.items()}
 stack=[];counts=collections.Counter()
 for g,t,d in walk(ids[n]):
  if d:
   P,M,R=stack[d-1];q=t.m_LocalRotation;u=rot([q.x,q.y,q.z,q.w])
   z=(P+M@xyz(t.m_LocalPosition),M@u@np.diag(xyz(t.m_LocalScale)),R@u)
  else:z=(p,r@np.diag(s),r)
  stack=stack[:d]+[z];P,M,R=z
  for _,ptr in g.m_Component:
   if not ptr.type.name.endswith('Collider'):continue
   c=ptr.read();layer=g.m_Layer
   role={12:'target',14:'target',22:'source',21:'occluder'}.get(layer,'trigger' if c.m_IsTrigger else 'solid')
   if n==57 and layer==27:role='source'
   loc=P;node=None
   if n==73:
    if layer not in (12,22):continue
    j=counts[layer];counts[layer]+=1
    if j>=len(N):continue
    node=N[j];loc=pos(B[node])
   if ends:
    if g.m_Name not in ends:continue
    loc=ends[g.m_Name]
   h=dict(block=i,role=role,tag=g.m_Tag,layer=layer,name=g.m_Name,shape=ptr.type.name,enabled=c.m_Enabled,trigger=c.m_IsTrigger,node=node)
   if not hasattr(c,'m_Center'):
    h.update(origin=arr(P),matrix=arr(M),unresolved=True);shapes.append(h);continue
   C=loc+M@xyz(c.m_Center);scale=np.linalg.norm(M,axis=0)
   h.update(center=arr(C),axes=arr(R))
   if hasattr(c,'m_Size'):ext=scale*xyz(c.m_Size)/2;h['half']=arr(ext)
   elif hasattr(c,'m_Height'):
    h.update(height=c.m_Height,direction=c.m_Direction,radius=c.m_Radius,scale=arr(scale),unresolved=True);shapes.append(h);continue
   else:ext=float(max(scale)*c.m_Radius);h['radius']=ext
   geom.append((len(shapes),i,role,C,R,ext));shapes.append(h)
def gap(x,y):
 _,_,_,p,U,a=x;_,_,_,q,V,b=y;delta=p-q
 if np.isscalar(b) and not np.isscalar(a):return gap(y,x)
 if np.isscalar(a):
  if np.isscalar(b):return np.linalg.norm(delta)-a-b
  return np.linalg.norm(np.maximum(abs(V.T@delta)-b,0))-a
 axes=np.vstack((U.T,V.T,np.cross(U.T[:,None],V.T).reshape(-1,3)))
 lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-7]/lengths[lengths>1e-7,None]
 return max(abs(axes@delta)-abs(axes@U)@a-abs(axes@V)@b)
def pairs(A,D,same=False):
 out=[]
 centers=np.array([y[3] for y in D])
 radii=np.array([np.linalg.norm(y[5]) for y in D])
 for x in A:
  for j in np.flatnonzero(np.linalg.norm(centers-x[3],axis=1)<=radii+np.linalg.norm(x[5])+.000101):
   y=D[j]
   if x[1]==y[1] or same and x[0]>=y[0]:continue
   if np.linalg.norm(x[3]-y[3])>np.linalg.norm(x[5])+np.linalg.norm(y[5])+.0001:continue
   v=gap(x,y)
   if v<=.0001:out.append([x[1],y[1],x[0],y[0],round(float(v),7)])
 return out
src,tgt,sol=[[x for x in geom if x[2]==role] for role in ('source','target','solid')]
links=pairs(src,tgt);hits=pairs(sol,sol,True)
edges={(x,y) for x,y,*_ in links}
print(len(blocks),len(shapes),len(links),len(hits))

def by(k,m=None):return [i for i,b in blocks.items() if b['id']==k and (m is None or float(b['mass'] or -1)==m)]
def dest(i):return sorted(y for x,y in edges if x==i)
checks=[]
for w in by(2):
 for l in set(dest(w))&set(by(73,.01)):
  for h in by(73,6.2):
   if l in dest(h):
    checks.append(dict(wheel=w,light=l,heavy=h,hullCandidates=sorted(set(dest(h))&set(by(35))),reverse=sorted(set(dest(l))&{w,h})))
armor=[(x,y) for x in by(29) for y in dest(x) if y in by(17)]
bridge=[i for i in by(73) if set(dest(i))&set(by(17)) and set(dest(i))&set(by(39))]
multi=collections.defaultdict(set)
for x,y,j,k,v in links:multi[j].add(y)
report=dict(blocks=blocks,shapes=shapes,source_to_target=links,solid_overlaps=hits,ambiguous={k:sorted(v) for k,v in multi.items() if len(v)>1},suspension=checks,armor_to_saw=armor,bridge=bridge,unknown=[i for i in blocks if blocks[i].get('unsupported')])
print('suspension',len(checks),'reverse',sum(bool(t['reverse']) for t in checks),'armour',armor,'bridge',bridge,'ambiguous',len(report['ambiguous']))
if '--test' in sys.argv[3:]:
 assert len(checks)==len({t['light'] for t in checks})==len({t['wheel'] for t in checks})==len({t['heavy'] for t in checks})==12
 assert all(not t['reverse'] and 390 in t['hullCandidates'] for t in checks)
 assert armor==[(i,385) for i in range(374,378)] and 378 in bridge and not report['unknown']
out=Path.cwd()/(Path(sys.argv[1]).stem+'.geometry.json')
out.write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
print(out)
