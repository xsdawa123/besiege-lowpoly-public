# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from mesh import *
from geometry import Scene
from hybridfit.codec import Spec
from hybridfit.tracks import segments
import shutil
s=Scene('input');rows=read('plan.json');key={k:i for i,k in enumerate(read('notes.json'))}
for i in rows:i['units']=[]
def reg(fn):
 def do(ks,*args):
  n='part_%03d'%len(s.items)
  for k in ks.split():rows[key[k]]['units'].append(n)
  s.section=ks;fn(*(np.asarray(a)*.001 for a in args))
 return do
P=reg(s.profile);Q=reg(s.prism);B=reg(s.box);C=reg(s.cyl)
def H(k,y,Y,xz,dx=0,dz=0): Q(k,[(x,y,z) for x,z in xz],[dx,Y-y,dz])
def X(k,z,Z,xy):Q(k,[(x,y,z) for x,y in xy],[0,0,Z-z])
def co(k,q,mid,half,side=1,extend=0):
 q=np.array(q,float)*[side,1,1];m=(q+np.roll(q,-1,axis=0))/2
 for i,p in enumerate(mid):
  if p is not None:m[i]=np.array(p)*[side,1,1]
 if extend:
  for j in range(4):
   d=q[j]-m[j];q[j]+=extend*d/np.linalg.norm(d)
   d=q[j]-m[j-1];q[j]+=extend*d/np.linalg.norm(d)
  for j in range(4):
   if mid[j] is None:m[j]=(q[j]+q[(j+1)%4])/2
 q*=.0025;m*=.0025
 sp=Spec(q,m,pos=q[0],scale=[half*.00025]*3,thickness=10.)
 for a in k.split():rows[key[a]]['units'].append('part_%03d'%len(s.items))
 s.section=k;s.skin(sp)
def mark():print(len(s.items))
# Road wheels sampled independently, mirrored sides have staggered axles.
for u,h in [(1,'L'),(-1,'R')]:
 off=129 if u<0 else 0
 out=[(-2200+off,-10),(2260+off,-10),(3105,470),(3222,716),(3151,954),(2948,1083),(-2840,1094),(-3101,973),(-3215,691),(-3135,439),(-2940,276)]
 for a in segments(out,73):P(h+'track',*sorted([923*u,1590*u]),a)
 for i in ([2,3,4,5,6,75,77,79,81,83,85] if u>0 else [7,8,9,10,11,87,89,96,98,100,102]):
  low,high=s.bounds(i)*1000;x,y,z=(low+high)/2
  r=(high[2]-low[2])/2
  C(h+'wheels',[low[0],y,z],[high[0],y,z],r)
  if i>11:C(h+'arms',[820*u,545,z+315],[1176*u,y,z],76)
mark()
P('bel bow aft',-868,868,[(-2860,453),(2928,453),(2780,1085),(-3030,1085)])
P('aft bel',-867,867,[(-3287,926),(-2860,453),(-2540,453),(-2593,1552)])
P('bow bel',-847,847,[(2510,456),(2928,453),(3351,749),(2775,1075)])
B('deck',-871,871,1050,1478,-2593,1720)
H('deck bow',1045,1478,[(-1326,1669),(1326,1669),(725,2136),(-725,2136)])
Q('deck bow',[(-725,1478,2136),(725,1478,2136),(0,1397,2763)],[0,-413,0])
for u,h in [(1,'L'),(-1,'R')]:
 def xy(x0,x1):return sorted([x0*u,x1*u])
 def side(k,p,d):Q(k,np.array(p)*[u,1,1],np.array(d)*[u,1,1])
 X('deck',-2660,1675,[(810*u,1054),(1400*u,1399),(1326*u,1478),(810*u,1478)])
 # shared pike ridge
 A=(0,918,3592);D=(0,1397,2763);E=(726,1493,2141);F=(1299,1516,1732)
 G=(848,749,3351);J=(1339,1462,1800)
 side('bow',[A,G,J,D],[-108,-228,-331])
 side('bow',[D,J,F,E],[-108,-228,-331])
 # The common lower face is already on the central chine prism.
 side('bow deck',[(860,1085,2758),(1400,1399,1743),(1400,1399,1480),(860,1085,1480)],[-251,88,0])
 side('bow',[(581,1046,2982),(677,1011,2982),(677,901,3172),(581,936,3172)],[0,190,-47])
 # spare plates parallel to glacis
 def armor(x,z):return (x,918-.365*x+.578*(3592-z),z)
 side('extra',[armor(x,z) for x,z in [(59,2873),(398,2873),(398,3398),(59,3402)]],[0,68,17])
 # front and rear mudguards
 co(h+'wing',[(787,1174,2870),(787,835,3428),(1643,835,3428),(1643,1174,2870)],[(787,1082,3216),None,(1643,1082,3216),None],34,u)
 P(h+'wing',*xy(779,1589),[(1690,1149),(2910,1130),(2910,1206),(1710,1258)])

 X(h+'rack',-2658,1741,[(1100*u,1181),(1600*u,1181),(1410*u,1415),(1125*u,1415)])
 P(h+'skirt',*xy(1570,1651),[(-2501,989),(2130,989),(2130,1220),(-2501,1220)])
 P(h+'skirt',*xy(1570,1651),[(2130,989),(3100,847),(3100,1167),(2130,1220)])
 P(h+'skirt',*xy(1570,1651),[(-3392,850),(-2501,989),(-2501,1220),(-3240,1185)])
 co(h+'mud',[(850,606,-3462),(860,1197,-2921),(1589,1197,-2921),(1589,606,-3462)],[(860,1080,-3305),None,(1589,1080,-3305),None],31,u)
 P(h+'mud',*xy(840,1587),[(-3060,1138),(-2580,1127),(-2580,1472),(-3141,1180)])
B('deck',-948,948,1431,1514,-2586,-222)
B('deck',-899,899,1500,1583,-2466,-1763)
B('deck',-806,806,1500,1580,-1717,-894)
C('beam',[1584,1360,-2611],[1584,1360,349],137)
C('light',[555,1410,2386],[555,1474,2666],86)
C('light',[659,1336,2337],[704,1402,2591],59)
for u in [-1,1]:
 if u==1:
  co('cable aft',[(8,1482,-2689),(1020,1546,-2546),(1020,1546,-2433),(8,1528,-2510)],[(263,1503,-2720),None,(450,1523,-2524),None],59,u)
 else:
  co('cable aft',[(-75,1502,-2690),(1060,1540,-2550),(1060,1540,-2478),(-75,1514,-2487)],[(348,1516,-2674),None,(415,1530,-2497),None],59,u)
C('cable aft',[242,1557,-2688],[398,1577,-2701],63)
C('bow',[0,1412,2456],[0,1517,2456],123)
mark()
s.layer='upper'
C('base',[0,1432,855],[0,1556,855],1093)
# 4 sectors per side. Ordered back axis -> shoulder -> fore cheek -> gun recess.
lo=[(0,1548,-684),(503,1548,-626),(910,1548,-392),(1286,1548,67),(1418,1548,653),(1304,1548,1204),(1054,1548,1675),(716,1548,2068),(284,1548,2114)]
lower=[(0,1645,-706),None,(883,1645,-390),None,(1372,1645,656),None,(1012,1645,1674),None,(284,1645,2213)]
mid=[(0,1782,-614),(466,1782,-539),(842,1782,-300),(1176,1782,110),(1262,1782,654),(1165,1782,1134),(950,1782,1639),(554,1782,2168),(284,1782,2259)]
upper=[(0,2010,-386),None,(641,2007,-162),None,(953,2012,640),None,(686,1984,1480),None,(284,1972,2220)]
hi=[(0,2237,-114),(326,2237,-51),(586,2237,188),(667,2237,404),(580,2237,602),(447,2230,693),(384,2209,968),(361,2144,1552),(284,2079,2040)]
for u,h in [(1,'L'),(-1,'R')]:
 for i in range(0,8,2):
  k='rear' if i==0 else h+'cheek'
  j=i+2
  for L,M,U in [(lo,lower,mid),(mid,upper,hi)]:
   co(k, [L[i],L[j],U[j],U[i]], [L[i+1],M[j],U[i+1],M[i]],34,u,12)
 # underside
 for i,j in [(2,4),(4,8)]:
  q=[lo[i],lo[j],(max(0,lo[j][0]*.53),1548,660+(lo[j][2]-660)*.53),(max(0,lo[i][0]*.53),1548,660+(lo[i][2]-660)*.53)]
  co('base',q,[lo[(i+j)//2],None,None,None],29,u,8)
# Same rear underside, shared transverse panel
co('base',[(-920,1548,-389),(920,1548,-389),(477,1548,126),(-477,1548,126)],[(0,1548,-693),None,(0,1548,-38),None],29)
mark()
C('roof',[0,2112,326],[0,2276,326],526)
for u in [-1,1]:
 C('lids roof',[u*389,2070,380],[u*389,2282,380],320)
 C('lids',[u*389,2264,380],[u*389,2340,380],269)
C('lids',[433,2327,365],[433,2402,365],152)
Q('roof',[(-466,2271,640),(466,2271,640),(371,2110,2048),(-371,2110,2048)],[0,-119,0])
P('lip',-390,390,[(1778,2093),(2200,2054),(2256,2112),(1785,2163)])
exec(Path(__file__).with_name('loft17.py').read_text(encoding='utf-8-sig'))
C('tube',[0,1796,2512],[0,1796,4040],112)
C('tube',[0,1796,4022],[0,1796,5981],86)
C('tube',[0,1796,5919],[0,1796,6081],136)
C('tube',[0,1796,6421],[0,1796,6540],154)
for j in [1649,1872]: B('tube',-107,107,j,j+72,6053,6443)
C('ant',[885,2025,789],[885,2933,789],16)
C('roof mg',[-128,2106,-202],[-128,2408,-202],238)
B('mg',-190,-63,2387,2680,-165,81)
B('mg',-205,-54,2581,2738,-456,357)
C('mg',[-128,2659,-1174],[-128,2659,-409],37)
B('mg',-531,-184,2440,2681,-286,2)
mark()
d=Path(sys.argv[1]);d.mkdir(exist_ok=False);save(d/'plan.json',rows)
for file in ('build13.py','loft17.py','mesh.py','notes.json'):shutil.copy(file,d)
s.save(d)
