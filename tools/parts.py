# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Source inventory, isolated measurements and review ledger. No vehicle IDs."""
import argparse,json,hashlib,sys,subprocess,os
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def write(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def labels(i,j,n):
 return connected_components(coo_matrix((np.ones(len(i),bool),(i,j)),shape=(n,n)),directed=False)[1]
def batches(k):
 order=np.argsort(k,kind='stable')
 for ix in np.split(order,np.flatnonzero(np.diff(k[order]))+1):
  yield int(k[ix[0]]),ix
def cuts(tri,ids,dest):
 # Each triangle is tested against the section levels of its own part.
 n=ids.max()+1
 lo=np.full((n,3),np.inf);hi=-lo
 np.minimum.at(lo,ids,tri.min(1));np.maximum.at(hi,ids,tri.max(1))
 res=[]
 for k in range(3):
  for frac in [.25,.5,.75]:
   h=lo[:,k]+frac*(hi[:,k]-lo[:,k])
   q=tri[:,:,k]-h[ids,None]
   # half-open convention, coplanar faces are not crossing segments
   hit=(q.min(1)<0)&(q.max(1)>=0)
   ii=np.flatnonzero(hit);q=q[ii]
   r,c=np.nonzero((q<0)!=(np.roll(q,-1,axis=1)<0))
   a=tri[ii[r],c];b=tri[ii[r],(c+1)%3]
   pts=(a+(b-a)*(q[r,c]/(q[r,c]-q[r,(c+1)%3]))[:,None]).reshape(-1,2,3)
   valid=np.any(pts[:,0]!=pts[:,1],axis=1)
   pts=pts[valid];ii=ii[valid]
   dest['cut'+str(len(res))]=pts
   dest['face'+str(len(res))]=ii
   res.append(np.bincount(ids[ii],minlength=n))
 return np.stack(res,axis=1)
def stats(t,ids):
 cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 w=np.linalg.norm(cross,axis=1)/2
 out=[]
 for k,i in batches(ids):
  pts=t[i].reshape(-1,3);a=w[i];s=a.sum()
  center=np.average(t[i].mean(1),weights=a,axis=0) if s else pts.mean(0)
  u=t[i]-center;v=u.sum(1)
  # exact second moment of the surface, independent of triangle density
  cov=(np.einsum('i,ijk,ijl->kl',a,u,u)+v.T@(a[:,None]*v))/(12*s) if s else np.zeros((3,3))
  eig,R=np.linalg.eigh(cov)
  out.append(dict(id=k,faces=len(i),area=float(s),center=center.tolist(),bounds=[pts.min(0).tolist(),pts.max(0).tolist()],axes=R.T[::-1].tolist(),variance=eig[::-1].tolist()))
 return out
def scan(a):
 d=a.out;d.mkdir(exist_ok=True,parents=True)
 if (d/'inventory.json').exists():raise ValueError('Use a fresh directory to keep previous records')
 m=np.load(a.src);v=m['v'].astype(float);f=m['f'].astype(np.int64)
 if not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError('invalid mesh')
 n=len(f);t=v[f]
 o=m['offsets'] if 'offsets' in m and not a.blind else np.array([0,n])
 if o[0]!=0 or o[-1]!=n or np.any(np.diff(o)<=0):raise ValueError('invalid offsets')
 group=np.repeat(np.arange(len(o)-1),np.diff(o))
 # Join only exact coordinates for discovery; preserve the original faces and vertices.
 idx=np.unique(v,axis=0,return_inverse=True)[1].reshape(-1)[f]
 edges=np.sort(np.stack((idx,np.roll(idx,-1,axis=1)),axis=-1).reshape(-1,2),axis=1)
 order=np.lexsort(edges.T);e=edges[order]
 starts=np.r_[0,np.flatnonzero(np.any(np.diff(e,axis=0),axis=1))+1]
 cnt=np.diff(np.r_[starts,len(e)])
 # Non-manifold edges are ambiguous, keep their faces and store incidence.
 z=starts[cnt==2];i=order[z]//3;j=order[z+1]//3
 norms=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);length=np.linalg.norm(norms,axis=1)
 norms/=np.where(length>0,length,1)[:,None]
 ok=(length[i]>0)&(length[j]>0)&(i!=j);i=i[ok];j=j[ok]
 island=labels(i,j,n)
 keep=(norms[i]*norms[j]).sum(1)>=np.cos(np.deg2rad(a.angle))
 patch=labels(i[keep],j[keep],n)
 cut={};rows=stats(t,island);counts=cuts(t,island,cut)
 for row,c in zip(rows,counts):row['cuts']=c.tolist()
 np.savez_compressed(d/'sections.npz',**cut)
 # Preserve small material islands even on an otherwise connected or ungrouped shell.
 material=m['material'] if 'material' in m else np.zeros(n,dtype=np.int32)
 names=m['materials'].tolist() if 'materials' in m else ['']
 if material.shape!=(n,) or material.min()<0 or material.max()>=len(names):
  raise ValueError('invalid material mapping')
 same=(material[i]==material[j]) & (group[i]==group[j])
 piece=labels(i[same],j[same],n)
 ids,seed,count=np.unique(piece,return_index=True,return_counts=True)
 low=np.full((len(ids),3),np.inf);high=-low
 np.minimum.at(low,piece,t.min(1));np.maximum.at(high,piece,t.max(1))
 area=np.bincount(piece,weights=length*.5)
 write(d/'details.json',dict(materials=names,pieces=[
  dict(id=int(k),group=int(group[b]),material=int(material[b]),island=int(island[b]),
       seed=int(b),faces=int(count[k]),area=float(area[k]),bounds=[low[k].tolist(),high[k].tolist()])
  for k,b in zip(ids,seed)]))
 np.savez_compressed(d/'faces.npz',piece=piece,material=material,group=group,island=island,patch=patch,degenerate=np.flatnonzero(length==0),edge=e[starts],count=cnt,incidence=order//3)
 info=dict(pieces=len(ids),materials=len(names),source=digest(a.src),blind=a.blind,angle=a.angle,faces=n,groups=int(group.max()+1),islands=len(rows),patches=int(patch.max()+1),degenerate=int((length==0).sum()),boundary=int((cnt==1).sum()),ambiguous=int((cnt>2).sum()),mapping=digest(d/'faces.npz'))
 write(d/'islands.json',rows);write(d/'groups.json',stats(t,group))
 # compact patch index with bounds and a seed face
 lows=np.full((info['patches'],3),np.inf);highs=-lows
 np.minimum.at(lows,patch,t.min(1));np.maximum.at(highs,patch,t.max(1))
 key,seed,size=np.unique(patch,return_index=True,return_counts=True)
 np.savetxt(d/'patches.csv',np.c_[key,seed,size,island[seed],lows,highs],fmt=['%d']*4+['%.10g']*6,delimiter=',',header='patch,seed_face,faces,island,x0,y0,z0,x1,y1,z1',comments='')
 write(d/'inventory.json',info);print(info,flush=True)
def partition(d,plan):
 m=np.load(d/'faces.npz');rows=read(plan)
 if not rows or len(set(x['name'] for x in rows))!=len(rows):raise ValueError('Empty or duplicate part names')
 ids=np.full(len(m['group']),-1,dtype=int)
 keys={k:m[k] for k in ['group','island','patch','piece','material'] if k in m};keys['face']=np.arange(len(ids))
 for i,row in enumerate(rows):
  sel=np.zeros(len(ids),bool)
  for k,val in row['select'].items():
   sel|=np.isin(keys[k],val)
  if not sel.any() or (ids[sel]!=-1).any():raise ValueError('Empty or overlapping assignment: '+row['name'])
  ids[sel]=i
 if (ids<0).any():raise ValueError('Unassigned faces: '+str((ids<0).sum()))
 return rows,ids
def plan_hash(p,model):
 rows=read(p)
 if not model:rows=[{k:v for k,v in row.items() if k!='units'} for row in rows]
 return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
def measure(a):
 import trimesh as tr
 d=a.out;r=a.report
 info=read(d/'inventory.json')
 if digest(a.src)!=info['source'] or digest(d/'faces.npz')!=info['mapping']:raise ValueError('Source or mapping changed')
 rows,ids=partition(d,a.plan);b=np.load(a.src);t=b['v'][b['f']]
 units={}
 if a.model:
  scene=tr.load(a.model,force='scene',process=False)
  for name in scene.graph.nodes_geometry:
   matrix,key=scene.graph[name];mesh=scene.geometry[key].copy();mesh.apply_transform(matrix)
   units[name]=mesh.triangles
  used=set(n for row in rows for n in row.get('units',[]))
  if set(units)!=used:raise ValueError('Unassigned or unknown units '+str(set(units)^used))
 r.mkdir(parents=True,exist_ok=False)
 data={};counts=cuts(t,ids,data);np.savez_compressed(r/'sections.npz',ids=ids,**data)
 sections=stats(t,ids)
 for i,ix in batches(ids):
  row=rows[i];x=sections[i];x.update(name=row['name'],units=row.get('units',[]),cuts=counts[i].tolist())
  part=np.concatenate([units[k] for k in x['units']]) if a.model and x['units'] else np.empty((0,3,3))
  if len(part):x['candidate']=stats(part,np.zeros(len(part),int))[0]
  np.savez(r/f'{i}.npz',src=t[ix],dst=part)
 write(r/'measure.json',sections)
 blender=a.blender or os.environ.get('BLENDER') or 'D:/steam/steam1/steamapps/common/Blender/blender.exe'
 subprocess.run([blender,'-b','--factory-startup','--python-exit-code','2','-P',str(Path(__file__).with_name('part_views.py').resolve()),'--',str(r.resolve()),str(a.pixels)],check=True)
 from PIL import Image,ImageDraw,ImageFont
 audit=[]
 for i,x in enumerate(sections):
  p=np.load(r/f'{i}_views.npz');src=p['src'];dst=p['dst']
  metrics=[]
  for u,v in zip(src,dst):
   valid=(u>0)&(v>0);err=np.abs(u[valid]-v[valid])
   metrics.append(dict(src=int((u>0).sum()),dst=int((v>0).sum()),missing=int(((u>0)&(v==0)).sum()),extra=int(((v>0)&(u==0)).sum()),p95=float(np.quantile(err,.95)) if err.size else None))
  x['directions']=p['directions'].tolist();x['views']=metrics;x['pixel']=float(p['pixel'])
  board=Image.new('RGB',(4*a.pixels,6*(a.pixels+22)),'#192631')
  draw=ImageDraw.Draw(board)
  for j,tag in enumerate(['+P1','-P1','+P2','-P2','+P3','-P3','oblique A','oblique B']):
   u,v=src[j],dst[j];col=j%4;line=j//4
   for k,mode in enumerate(['source','candidate','overlay']):
    left=col*a.pixels;top=(3*line+k)*(a.pixels+22)
    draw.text((left+4,top+3),f'{i:03d} {tag} {mode}',fill='white')
    if k==2:
     rgb=np.full((*u.shape,3),[21,34,44],dtype=np.uint8)
     rgb[(u>0)&(v>0)]=[157,177,174]
     rgb[(u>0)&(v>0)&(np.abs(u-v)>2*x['pixel'])]=[219,123,222]
     rgb[(u>0)&(v==0)]=[253,158,54];rgb[(v>0)&(u==0)]=[44,199,245]
    else:
     z=(u,v)[k];g=np.clip((z-p['near'])/p['span'],0,1)
     rgb=np.where((z>0)[:,:,None],np.array([221,243,218])*(1-.76*g[:,:,None]),[39,55,65]).astype('uint8')
    board.paste(Image.fromarray(rgb),(left,top+22))
  board.save(r/f'{i}.png')
  audit.append(dict(id=i,name=x['name'],status='pending',observation='',dimensions='',interfaces='',tradeoff='',evidence=[f'{i}.png']))
 write(r/'measure.json',sections)
 meta=dict(source=info['source'],plan=plan_hash(a.plan,a.model),model=digest(a.model) if a.model else None,tools=[digest(Path(__file__)),digest(Path(__file__).with_name('part_views.py')),digest(Path(__file__).with_name('autoview.py'))],measure=digest(r/'measure.json'),sections=digest(r/'sections.npz'),images=[digest(r/f'{i}.png') for i in range(len(rows))])
 write(r/'manifest.json',meta);write(r/'review.json',dict(manifest=digest(r/'manifest.json'),parts=audit))
 print('Measured',len(rows),'parts. Pending review:',len(rows))
def check(a):
 r=a.report;m=read(r/'manifest.json');review=read(r/'review.json')
 if (review['manifest']!=digest(r/'manifest.json') or m['source']!=digest(a.src) or m['plan']!=plan_hash(a.plan,a.model)
     or m['model']!=(digest(a.model) if a.model else None) or m['measure']!=digest(r/'measure.json') or m['sections']!=digest(r/'sections.npz')
     or m['tools']!=[digest(Path(__file__)),digest(Path(__file__).with_name('part_views.py')),digest(Path(__file__).with_name('autoview.py'))]):raise ValueError('Stale review')
 rows=read(r/'measure.json');bad=[];loss=[]
 if len(rows)!=len(review['parts']):raise ValueError('Missing review rows')
 for i,(x,y) in enumerate(zip(rows,review['parts'])):
  valid=['kept','simplified','omitted'] if a.model else ['observed']
  if y['status'] in ['simplified','omitted']:loss.append(x['name'])
  if (y['id']!=i or x['name']!=y['name'] or y['status'] not in valid or
      any(not isinstance(y.get(k),str) or not y[k].strip() for k in ['observation','dimensions','interfaces','tradeoff']) or
      not y['evidence'] or any(not (r/f).is_file() for f in y['evidence']) or
      digest(r/f'{i}.png')!=m['images'][i] or
      (a.model and (bool(x['units'])==(y['status']=='omitted'))) or
      (not any(x['cuts']) or not any(v['src'] for v in x['views']) or
       (a.model and x['units'] and not any(v['dst'] for v in x['views']))) and len(y['evidence'])<2):
   bad.append(x['name'])
 print('Pending or invalid:',len(bad),bad,'Simplified/omitted:',loss)
 if bad:sys.exit(2)
 print('Records complete. This does not certify geometry or user approval.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['scan','measure','check'])
 p.add_argument('src',type=Path);p.add_argument('out',type=Path);p.add_argument('--angle',type=float,default=35);p.add_argument('--blind',action='store_true')
 p.add_argument('--plan',type=Path);p.add_argument('--report',type=Path);p.add_argument('--model',type=Path);p.add_argument('--blender');p.add_argument('--pixels',type=int,default=144)
 a=p.parse_args()
 if a.action!='scan' and (not a.report or not a.plan):p.error('Need --plan and --report')
 if not (0<a.angle<180 and 96<=a.pixels<=1024):p.error('Check angle or pixels')
 dict(scan=scan,measure=measure,check=check)[a.action](a)
