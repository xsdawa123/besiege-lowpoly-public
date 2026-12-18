from roof20 import *
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
def planes(m):
 for q in m.triangles*1000:
  n=np.cross(q[1]-q[0],q[2]-q[0])
  if n[1]<.00001:continue
  yield Polygon(q[:,[0,2]]),np.array([-n[0],-n[2],n@q[0]])/n[1]
def calc(root):
 sc=tr.load(Path(root)/'back.glb',force='scene')
 get=lambda i:sc.geometry[names[i]]
 top=list(planes(get(128)))
 shell={i:list(planes(get(i))) for i in sides}
 stats=[]
 for half in [1,-1]:
  mask=box(0 if half==1 else -600,700,600 if half==1 else 0,1778)
  delta=[]
  for f,k in top:
   t=f.intersection(mask)
   if not t.area:continue
   for i in sides:
    for g,l in shell[i]:
     if not t.intersects(g):continue
     poly=t.intersection(g)
     if not poly.area:continue
     xz=np.asarray(poly.exterior.coords)
     v=np.c_[xz,np.ones(len(xz))]@(l-k)
     j=v.argmax()
     delta.append([float(v[j]),int(i),xz[j].tolist()])
  stats.append(max(delta))
 print(root,stats)
 # Independently cast over the *assembled* top, excluding intentional cast rims by only testing the top plate's exposed footprint.
 x=np.arange(-480,481,2)+.273;z=np.arange(613,2016,2)+.273
 r=heights(get(128),x,z[:,None]);c=heights(tr.util.concatenate([get(i) for i in sides]),x,z[:,None])
 h=heights(tr.util.concatenate([get(i) for i in (122,123,124,125,126,127,129)]),x,z[:,None])
 visible=(c>r)&(~np.isfinite(h)|(h<c))
 i,j=np.where(visible)
 if len(i): print('exposed',len(i),x[j].min(),x[j].max(),z[i].min(),z[i].max(),(c-r)[i,j].max())
 else:print('no exposed crossover')
 # Reference error on the large uninterrupted plate, omitting the hatch and small perimeter fittings.
 xc=np.arange(-360,361,4);zc=np.arange(754,1778,4)[:,None]
 refH=heights(orig,xc,zc)
 err=abs(refH-heights(get(128),xc,zc))
 print('median / p95',np.nanpercentile(err,[50,95]))
 return dict(highest_signed_overlap_mm=stats,exposed_count=len(i),p50_p95_mm=np.nanpercentile(err,[50,95]).tolist())
if __name__=='__main__':
 dump(Path(sys.argv[1])/'roof.json',{key:calc(key) for key in ('IS-3_150_R3',sys.argv[1])})
