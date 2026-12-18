from stats7 import *
from scipy.spatial import cKDTree
def parts(d):
 s=tr.load(Path(d)/'all.glb',force='scene')
 labels=read(Path(d)/'units.json')
 return [(a['zone'],s.geometry['part_%03d'%i]) for i,a in enumerate(labels)]
def area(p):
 src=parts('fit12/model');dst=parts(p)
 def union(L):return tr.boolean.union([m for k,m in L if any(z in k for z in ['rack','skirt','wing','bow','deck','bel','mud','aft','extra','beam','light'])])
 a=union(src);b=union(dst)
 for g,h in [(a,b),(b,a)]:
  diff=tr.boolean.difference([g,h])
  print('largest diff',[(round(i.volume*1e6),fmt(i.bounds,1000)) for i in sorted(diff.split(only_watertight=False),key=lambda i:-i.volume)[:6]])
  for x in [0,.85]:
   vv=diff.vertices
   pts=vv[(np.abs(vv[:,0])>=x)&(np.abs(vv[:,0])<(x+.85))]
   if len(pts):
    p,d,ix=tr.proximity.closest_point_naive(h,pts)
    print('max error mm',round(1000*d.max(),2),fmt(pts[d.argmax()],1000))
def check(d):
 ms=[m for k,m in parts(d) if k=='root']
 shield=tr.util.concatenate(ms[-4:]);root=tr.util.concatenate(ms)
 for i,p in enumerate(ms[-4:]):print(i,'bounds',fmt(p.bounds,1000),'overlap cc',round(tr.boolean.intersection([p,ms[-4+(i+1)%4]]).volume*1e6,2), 'body',round(tr.boolean.intersection([p,tr.boolean.union(ms[:4])]).volume*1e6,2))
 x,y=np.meshgrid(np.arange(302.5,438),np.arange(1588.5,2018))
 o=np.c_[x.ravel(),y.ravel(),np.full(x.size,2800)]*.001;dirs=np.tile([0.,0.,-1],(len(o),1))
 def project(g):return cast(engine(g),o,dirs)[:,2].reshape(x.shape)*1000
 a=project(model(66));b=project(root)
 r=np.hypot(x-369,y-1795)
 for q in [a,b]:
  mask=(r<50)&~(q>2300)
  print('hole',mask.sum(),x[mask].min(),x[mask].max(),y[mask].min(),y[mask].max())
  print('filled',((r<34)&(q>2300)).sum(),'other gaps',((r>41)&(x>315)&(x<423)&(y>1630)&(y<1960)&~(q>2200)).sum())
 mask=(a>2200)&(x>310)&(r>40)
 print('mae',np.nanmean(abs(a[mask]-b[mask])),np.sum(~np.isfinite(b[mask])))
if __name__=='__main__':
 check(sys.argv[1]);area(sys.argv[1])
