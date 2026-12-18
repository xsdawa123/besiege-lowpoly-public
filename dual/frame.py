import numpy as np,json,hashlib,sys
from pathlib import Path as P
def get(src):
 a=np.load(P(src)/'mesh.npz');ns=json.loads((P(src)/'input.json').read_text())['groups']
 return a['v'],dict(zip(ns,np.split(a['f'],a['offsets'][1:-1])))
def put(d,v,g):
 d=P(d);d.mkdir(exist_ok=True,parents=True)
 np.savez(d/'mesh.npz',v=v,f=np.vstack(list(g.values())),offsets=np.cumsum([0]+list(map(len,g.values()))))
 (d/'input.json').write_text(json.dumps({'groups':list(g)}))
def points(v,f):
 # Independent of face order and of group order.
 ids=np.unique(f)
 return v[ids[np.linspace(0,len(ids)-1,min(len(ids),48),dtype=int)]]
def sketch(v,f):
 ids=np.unique(f);x=v[ids]
 # Four independent signed projections involve all vertices. Quantize only comparison tolerances.
 signs=np.random.default_rng(714).choice([-1.,1.],(4,len(ids)))
 return signs@x
def calibrate(src,key):
 v,g=get(src)
 (P(key+'.json')).write_text(json.dumps({n:[len(f),points(v,f).tolist(),sketch(v,f).tolist()] for n,f in g.items()}))
def fit(a,b,scaled=False):
 if np.array_equal(a,b):return np.eye(4)
 x=a-a.mean(0);y=b-b.mean(0)
 u,w,vt=np.linalg.svd(x.T@y)
 u[:,-1]*=np.sign(np.linalg.det(u@vt))
 r=(u@vt).T
 if scaled:r*=np.sum((x@r.T)*y)/np.sum(x*x)
 t=np.eye(4);t[:3,:3]=r;t[:3,3]=b.mean(0)-a.mean(0)@r.T
 return t
def move(x,t):return x@t[:3,:3].T+t[:3,3]
def prepare(src,key,d):
 v,g=get(src);ref=json.loads(P(key+'.json').read_text())
 if ref.keys()!=g.keys() or any(len(g[n])!=ref[n][0] for n in ref):raise ValueError('New plan required: groups')
 pairs=[(np.array(ref[n][1]),points(v,g[n])) for n in ref]
 a,b=[np.vstack(z) for z in zip(*pairs)]
 t=fit(a,b,True)
 for i in range(3):
  err=np.linalg.norm(move(a,t)-b,axis=1);mask=err<=max(1e-8,np.median(err)*3)
  if mask.sum()<.6*len(a):raise ValueError('Uncertain frame')
  t=fit(a[mask],b[mask],True)
 if abs(t-np.eye(4)).max()<1e-11:t=np.eye(4)
 inv=np.linalg.inv(t);canonical=move(v,inv).round(9) if not np.array_equal(t,np.eye(4)) else v
 transforms={}
 for i,(x,y) in enumerate(pairs):
  y=move(y,inv)
  if abs(x-y).max()<1e-7:continue
  u=fit(x,y)
  if abs(move(x,u)-y).max()>1e-5:raise ValueError('Nonrigid group '+str(i))
  transforms[i]=u
 for i,n in enumerate(ref):
  f=g[n];x=canonical
  if i in transforms:
   ids=np.unique(f);x=x.copy();x[ids]=move(x[ids],np.linalg.inv(transforms[i]))
  if abs(sketch(x,f)-ref[n][2]).max()>2e-5:raise ValueError('Projection mismatch '+str(i))
 put(d,canonical,{n:g[n] for n in ref})
 return t,transforms
if __name__=='__main__':
 calibrate('work/cal','hstv')
 calibrate('../work/run_20261217_083916_378052/input','type_frame')
