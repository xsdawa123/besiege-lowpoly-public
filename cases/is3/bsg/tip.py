from export17 import *
from hybridfit.codec import entry,prism,sample
import trimesh as tr
from copy import deepcopy
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
base=load('IS-3_150/skins.json')['records']
records=deepcopy(base)
plan=load(folder/'plan.json')
def put(i,sp,kind,group=None):
 k=names[i]
 records[k]=entry(sp,kind,[k])
 if group:
  for a in plan:
   if k in a['units']:a['units'].remove(k)
   if a['name'].split()[0] in group.split():a['units'].append(k)
def co(i,q,m,half,side,ext=0):
 q=np.array(q,float)*[side,1,1];m=np.array(m,float)*[side,1,1]
 if ext:
  for j in range(4):
   d=q[j]-m[j+(0 if j%2==0 else -1)];q[j]+=ext*d/np.linalg.norm(d)
  for j in [1,3]:
   a=m[j]-(m[0]+m[2])*.5;m[j]+=ext*a/np.linalg.norm(a)
 q*=.0025;m*=.0025
 put(i,Spec(q,m,pos=q[0],scale=[half*.00025]*3,thickness=10.),'coons')
lo=[(0,1546,-682),(497,1546,-607),(911,1546,-391),(1280,1546,69),(1418,1546,653),(1300,1546,1200),(1056,1546,1679),(712,1546,2056),(281,1546,2112)]
mid=[(0,1864,-542),(763,1862,-257),(1171,1851,654),(908,1853,1612),(277,1814,2294)]
hi=[(0,2234,-114),(320,2234,-49),(598,2238,180),(634,2239,401),(466,2236,579),(388,2209,840),(352,2188,1135),(331,2147,1650),(277,2090,2066)]
if Path("opt18.npy").exists():
 a=np.load("opt18.npy");lo=a[:9];mid=a[9:14];hi=a[14:]
for u,h,b,r in [(1,'L',101,0),(-1,'R',111,14)]:
 for j in range(4):
  i=2*j
  co(b+i,[lo[i],lo[i+2],hi[i+2],hi[i]],[lo[i+1],mid[j+1],hi[i+1],mid[j]],34,u,6)
 def add(i,p,d,group=None):
  put(i,prism(np.array(p)*[u,1,1],np.array(d)*[u,1,1],.0025),'prism'+str(len(p)),group)
 sh=h+'wing '+h+'rack'
 X=2 if u<0 else 0
 add(69+r,[(779,1149,1680),(779,1130,2910),(779,1206,2910),(779,1216,1680)],[810,0,0])
 add(70+r,[(1394,1417,1780),(1585,1198,1780),(1100,1198,1780),(1125,1417,1780)],[0,0,-4368])
 add(65+r,[(860,1085,2758),(1400,1399,1743),(1400,1399,1480),(860,1085,1480)],[-218,52,0])
 add(b+1,[(872+X,1209,2532),(1576+X,1209,2250),(1329+X,1489,1769)],[-30,-74,-161],sh)
 add(b+3,[(1576+X,1209,2250),(1576+X,1209,1715),(1329+X,1489,1769)],[-264,-56,-21],sh)
 add(b+5,[(1299,1516,1733),(1393,1415,1797),(1393,1415,-2591),(1299,1516,-2655)],[-60,-60,0],sh)
 add(b+7,[(1115,1197,1773),(1454,1197,1773),(1454,1265,1773),(1115,1265,1773)],[0,0,377],sh)
err=write_records(out,records,2.5)
dump(out/'plan.json',plan)
write(out.with_suffix('.bsg'),out/'skins.blocks.xml',[0,1.971,-3.78],[3.88,.70,9.85],([0,2.2,-2.7],[0,2.2,6.22],55))
scene=tr.Scene()
for i,(_,sp) in enumerate(read_bsg(out.with_suffix('.bsg'))):
 m=sample(sp,2.5)
 if m.volume<0:m.invert()
 scene.add_geometry(m,geom_name=names[i],node_name=names[i])
scene.export(str(out/'back.glb'))
print(err)
