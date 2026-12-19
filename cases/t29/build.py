# Besiege LowPoly | xsd | T29 exterior case
import numpy as np, hashlib
from pathlib import Path
d=np.load('input/mesh.npz')
if hashlib.sha256(b''.join(d[k].tobytes() for k in ('v','f','offsets'))).hexdigest() != 'ff096a77f44240da19a8f5e71e6fe216760c87b8e2f18b8fa832b3efb5573cd7':
 raise ValueError('Different mesh or ordering. Do not reuse this case.')
from pathlib import Path
import sys,json, numpy as np,trimesh as tr
from parts import read,write
from geometry import Scene
from hybridfit.surface import Spec,Surface
from hybridfit.codec import sample,checked
from hybridfit.tracks import segments,fingerprint
s=Scene(Path('input'));A=np.array; F=4.; fac=.001*F
rows=read(Path('plan.json'));layers=read(Path('layers.json'))
names=[x['name'] for x in rows]
for row in rows:row['units']=[]
def label(k):
 j=names.index(k)
 s.layer=next(name for name in layers if j in layers[name])
 s.section=k
 rows[j]['units'].append('part_%03d'%len(s.items))
def box(k,*vals):
 label(k);s.box(*(A(vals)*.001))
def cyl(k,a,b,r):
 label(k);s.cyl(A(a)*.001,A(b)*.001,r*.001)
def yz(k,x0,x1,pts):
 label(k);s.profile(.001*x0,.001*x1,A(pts)*.001)
def prism(k,q,d):
 label(k);s.prism(A(q)*.001,A(d)*.001)
def sheet(k,q,axis,depth,mid=None,thin=2.6):
 # Target outer patch and a signed inward offset. Restrict the offset to its principal direction.
 label(k);q=A(q,float);m=(q+np.roll(q,-1,axis=0))/2
 for h,pt in (mid or {}).items():m[h]=pt
 delta=np.eye(3)[axis]*depth*.5
 scales=np.full(3,thin);scales[axis]=abs(depth)/2
 knots=(q+delta)*fac
 sp=Spec(knots,(m+delta)*fac,pos=knots[0],scale=scales*fac/10,thickness=10.)
 try:s.skin(sp,F)
 except Exception as e:
  print(k,len(s.items),q);raise
def tube(k,x,y,z0,z1,r):cyl(k,[x,y,z0],[x,y,z1],r)
def cap(k,x,z,y0,y1,r):cyl(k,[x,y0,z],[x,y1,z],r)
def slab(k,x1,x2,line,depth):
 (z1,y1),(z2,y2)=line
 sheet(k,[(x1,y1,z1),(x2,y1,z1),(x2,y2,z2),(x1,y2,z2)],1,-depth)
def arc(k,x1,x2,pts,wall):
 # Circular rolled plate in YZ, offset normally
 label(k);q=A([[x,y,z] for x,y,z in [(x1,*pts[0]),(x2,*pts[0]),(x2,*pts[2]),(x1,*pts[2])]])
 mid=(q+np.roll(q,-1,axis=0))*.5
 mid[1,1:]=mid[3,1:]=pts[1]
 s.skin(Spec(q*fac,mid*fac,pos=q[0]*fac,scale=[wall*fac/20]*3,thickness=10.),F)
def merged(first,*extra):
 for e in extra:
  rows[names.index(e)]['units'].extend(rows[names.index(first)]['units'])
def bc(j):
 x=s.v[np.unique(s.f[s.offsets[j]:s.offsets[j+1]])]*1000
 return (x.min(0)+x.max(0))*.5
for l,u,jj in [('L',1,[4,21,83,57,60,56,54,87,92,95,9,10,11,12,13,14,8]),('R',-1,[5,52,106,98,101,89,91,105,109,112,15,16,17,18,19,20,7])]:
 dz=0 if u==1 else -43
 # radiused end guides with tangent breaks on the inclined runs
 outline=[(-2290+dz,-9),(3055,-9),(3215,83),(3881,588),(3960,829),(3895,1092),(3690,1264),(3450,1311),(-3039,1342),(-3284,1212),(-3418,955),(-3377,672),(-3214,516),(-2418+dz,28)]
 outline.pop(-1)
 for points in segments(outline,100):
  yz('track'+l,u*(1149 if u>0 else 1152),u*(1855 if u>0 else 1858),points)
 for k,j in enumerate(jj):
  x,y,z=bc(j)
  radius=[334,411][k] if k<2 else 334 if k<10 else 185
  lo,hi=(1160,1726) if k==1 else (1264,1661) if k<10 else (1057,1598)
  cyl(('ends' if k<2 else 'road' if k<10 else 'return')+l,[u*lo,y,z],[u*hi,y,z],radius)

print('running',len(s.items))
# Belly, glacis and raised centre, rear bevel
yz('tub',-1083,1083,[(-2985,800),(-2250,448),(3010,448),(3200,812)])
yz('tub',-1083,1083,[(-3032,779),(3190,749),(2937,1438),(-3081,1438)])
sheet('nose',[(-1031,568,3546),(1031,568,3546),(1031,881,3698),(-1031,881,3698)],2,-723,{0:[0,452,3092],1:[1031,722,3643],3:[-1031,722,3637]})
# Sloped upper glacis rolls down toward both hatch shoulders.
sheet('nose',[(-1032,880,3703),(1032,880,3703),(1032,1541,2796),(-1032,1541,2796)],2,-1680,{2:[0,1653,2640]})
yz('back',-889,889,[(-3443,845),(-2920,653),(-2900,1641),(-3512,1616)])
sheet('nose',[(-261,1661,2070),(261,1661,2070),(234,1623,2652),(-234,1623,2652)],1,-175,{0:[0,1659,2070],1:[258,1715,2344],2:[0,1634,2652],3:[-258,1715,2344]})
sheet('deck',[(-1082,1606,-3100),(1082,1606,-3100),(1082,1583,2067),(-1082,1583,2067)],1,-341,{1:[1082,1639,-1100],3:[-1082,1639,-1100],2:[0,1640,2067]})
yz('back',-408,408,[(-3585,1530),(-2920,1550),(-2963,1731),(-3522,1745)])
for l,u in [('L',1),('R',-1)]:
 sheet('shelf'+l,[(u*1021,1640,-1702),(u*1546,1640,-1702),(u*1546,1569,2403),(u*1021,1569,2403)],1,-154,{1:[u*1546,1649,580],3:[u*1021,1649,580]})
 box('wing'+l,u*1014,u*1903,1419,1461,-3080,3556)
 yz('wing'+l,u*996,u*1187,[(2905,1280),(3548,1123),(3432,1450),(2920,1465)])
 # closed internal edge by thickening only inwards
 yz('skirt'+l,u*1858,u*1904,[(-2950,1135),(3690,1135),(3742,1453),(-3200,1453)])
 arc('wing'+l,u*1082,u*1906,[(1441,3493),(1426,3710),(1345,3860)],47)
 arc('mud'+l,u*1072,u*1904,[(1438,-2990),(1301,-3380),(929,-3535)],54)
 tube('shelf'+l,u*1321,1601,-3280,-1660,150)
 slab('engine',u*92,u*1052,[(-3048,1661),(-418,1721)],99)
 # D-plan lid, rolled inner rear edge and low outer hinge edge.
 sheet('driver',[(u*531,1640,2287),(u*988,1621,2041),(u*1027,1551,2672),(u*550,1635,2628)],1,-116,{0:[u*699,1661,2076],1:[u*1027,1577,2352],2:[u*763,1618,2644],3:[u*529,1650,2465]})
 box('driver',u*616,u*816,1602,1713,2385,2458)
 tube('lights',u*950,1445,3330,3636,65)
for x in [-70,562]:slab('links',x-278,x+278,[(2986,1498),(3538,1101)],118)
# Hull MG blister follows a tilted inward sweep fitted against XY and XZ depths.
label('nose')
q=A([[-952,1055,3469],[-455,1055,3469],[-361,1322,3142],[-954,1365,3324]])
m=A([[-694,1055,3469],[-412,1190,3336],[-602,1375,3436],[-954,1240,3381]])
p=(q-[0,-47,225])*fac
s.skin(Spec(p,(m-[0,-47,225])*fac,pos=p[0],rot=[np.sin(.10296),0,0,np.cos(.10296)],scale=A([2.6,2.6,229.86])*fac/10,thickness=10.),F)
tube('bowMG',-717,1187,3112,3594,131);tube('bowMG',-717,1187,3550,3760,36)
print('lower',len(s.items))
cap('ring',0,879,1540,1816,1183)
# stations back -> front. y at ridge; outside shoulder, waist and lower roll.
# z, ridge, half top, y top, half waist, y waist, half bottom, y bottom
T0=[-1543,2934,825,2752,893,2274,610,1908]
T1=[-238,2934,1036,2726,1100,2278,754,1755]
T2=[727,2934,1178,2674,1234,2222,1213,1743]
T3=[2032,2748,535,2608,551,2195,481,1830]
stations=[T0,T1,T2,T3]
middle=[[-879,2934,921,2744,1023,2260,691,1835],[261,2934,1106,2712,1187,2260,1062,1748],[1530,2810,976,2615,1072,2220,1024,1755]]
# central mass under roof and bustle: preserve open space under the tail.
yz('tail',-614,614,[(-1560,1909),(-186,1746),(-185,2708),(-1560,2698)])
yz('breech',-522,522,[(-220,1727),(2160,1799),(2160,2552),(-220,2712)])
# Slight convex rear cap
sheet('tail',[(-626,1914,-1532),(626,1914,-1532),(852,2750,-1532),(-852,2750,-1532)],2,185,{0:(0,1918,-1630),1:(864,2290,-1542),2:(0,2790,-1658),3:(-864,2290,-1542)})
for l,u in [('L',1),('R',-1)]:
 def pt(r,k):return [u*r[k],r[k+1],r[0]]
 def top(r):return [-u*4,r[1],r[0]]
 def shoulder(r):return [u*(r[2]-8),r[3]+4,r[0]]
 def midtop(r):return [u*r[2]*.62,r[1]-.125*r[2],r[0]]
 for k,(left,right,mid) in enumerate(zip(stations,stations[1:],middle)):
  a,b,c=map(lambda x:A(x,float),[left,right,mid])
  a[0]-=9;b[0]+=9
  if k==2 and u<0:
   b[2:4]=[534,2531];c[2:4]=[968,2621]
  h='tail' if k==0 else 'cheek'+l
  if k==1:
   # split at the break of the undercut
   sheet(h,[pt(a,6),pt(b,6),A(pt(b,4))+[0,10,0],A(pt(a,4))+[0,10,0]],0,-u*783,{0:pt(c,6),2:A(pt(c,4))+[0,10,0],1:[u*1235,2022,b[0]],3:[u*986,2010,a[0]]})
   sheet(h,[pt(a,4),pt(b,4),pt(b,2),pt(a,2)],0,-u*766,{0:pt(c,4),2:pt(c,2),1:[u*(b[4]-29),2565,b[0]],3:[u*(a[4]-16),2565,a[0]]})
  else:
   sheet(h,[pt(a,6),pt(b,6),pt(b,2),pt(a,2)],0,-u*(642 if k==0 else 756),{0:pt(c,6),1:pt(b,4),2:pt(c,2),3:pt(a,4)})
  # Roof, crease along the crown, both halves extend inside the cast wall.
  if k==0:
   a[0]=-1549
   d=A(T2,float);d[0]+=9
   sheet('roof',[top(a),shoulder(a),shoulder(d),top(d)],1,-442,{0:midtop(a),1:shoulder(T1),2:midtop(d),3:top(T1)})
  if k==2:
   # A straight eave on either side of the crown, leaning back above the moving mantlet.
   q=A([[0,2934,a[0]],shoulder(a),[u*523,2636,2092],[0,2756,2056]],float)
   m=(q+np.roll(q,-1,axis=0))/2;m[0]=midtop(a);m[1]=[u*963,2617,1530];m[3]=[0,2802,1540]
   m[0]=[u*700,2800,a[0]];m[3]=[0,2808,1540]
   if u<0:
    # Driver-side sight recess. The inset edge is a boundary of the roof.
    q[1]=[-302,2892,a[0]];q[2]=[-553,2635,2092]
    m[0]=[-192,2940,a[0]];m[1]=[-584,2610,1745];m[2]=(q[2]+q[3])/2
    sheet('roof',[[-285,2889,718],[-1170,2685,718],[-957,2624,1538],[-507,2628,1538]],1,-230,
          {0:[-746,2792,718],1:[-1081,2656,1210],2:[-732,2626,1538],3:[-392,2778,1213]})
    yz('roof',-819,-580,[(1490,2574),(1580,2574),(1580,2698),(1490,2657)])
   d=A([0,-124,37.2]);p=(q+d)*fac;ang=-np.arctan(.3)/2
   label('roof')
   s.skin(Spec(p,(m+d)*fac,pos=p[0],rot=[np.sin(ang),0,0,np.cos(ang)],scale=A([2.6,np.linalg.norm(d),2.6])*fac/10,thickness=10.),F)
# tail crown
sheet('roof',[(-840,2720,-1538),(840,2720,-1538),(280,2880,-1538),(-280,2880,-1538)],2,187,{0:[0,2705,-1642],1:[623,2814,-1605],2:[0,2935,-1632],3:[-623,2814,-1605]})
print('cast',len(s.items))
# fittings
cap('cupola',0,-610,2777,3077,424)
cap('cupola',0,-651,3061,3144,286)
sheet('roof',[(-772,2924,-1371),(-488,2973,-1498),(-338,2996,-370),(-790,2926,-397)],1,-176,{0:[-642,2950,-1480],2:[-590,2965,-281],3:[-871,2910,-899]})
for u in [1,-1]:
 # Rounded oblique lids, outer sides follow the cast roof pitch.
 def lid(x,z):return [u*x,2973-.207*x+.005*z,z]
 sheet('ports',[lid(433,-28),lid(733,109),lid(698,516),lid(352,395)],1,-100,
       {0:lid(605,-21),1:lid(813,322),2:lid(491,533),3:lid(277,174)})
cyl('hatch',[-1090,2380,184],[-1225,2380,184],184)
for a,b,c,d in [(518,1160,1246,1512),(1127,1672,1224,1470)]:
 q=[[-c,2050,a],[-d,2050,a+113],[-d+(b-1160)*.29,2050,b-80],[-c+(b-1160)*.37+94,2050,b]]
 z0=a;z1=b;inn=1027 if z0>1000 else 1170;out=d-95
 # shaped fabric roll in vertical elevation
 h=0 if z0<1000 else 129
 sheet('packs',[(-1381+h,2012,z0+53),(-1371+h,2029,z1-59),(-1312+h,2448,z1-82),(-1337+h,2477,z0+100)],0,296,{0:[-1440+h,1955,(z0+z1)/2],1:[-1445+h,2240,z1-18],2:[-1394+h,2520,(z0+z1)/2],3:[-1430+h,2261,z0+34]})
cap('post',510,891,2720,3411,57)
box('aagun',448,606,3347,3482,370,1010)
box('aagun',595,936,3265,3484,819,981)
tube('aagun',510,3415,966,1986,26)
for x,z in [(-192,-1394),(554,-1249)]:cap('aerial',x,z,2750,6078 if x<0 else 6001,10)
print('fittings',len(s.items))
# Mantlet: real recessed optic aperture, no drawn surface mark.
box('mask',-695,633,1884,2509,2222,2467)
tube('mask',-453.5,2347,2450,2539,71.2)
outer=[[-689,1937],[-185,1937],[-185,2470],[-689,2470]]
theta=np.arange(4)*np.pi*.5+1.25*np.pi
def hole(a):return [-453.5+79.8*np.cos(a),2347+79.8*np.sin(a),2611]
for j in range(4):
 k=(j+1)%4
 sheet('mask',[[*([-693,1937] if j==0 else outer[j]),2607],[*outer[k],2607],hole(theta[k]),hole(theta[j]-.022 if j==0 else theta[j])],2,-209,{2:hole(theta[j]+np.pi/4)})
box('mask',-186,630,1936,2472,2222,2606)
# cast rounded top and lower sweeps
sheet('mask',[(-694,2465,2606),(-694,2611,2222),(-694,2393,2222),(-694,2440,2517)],0,1330,{0:[-694,2615,2463],2:[-694,2425,2357]})
sheet('mask',[(-684,1964,2597),(635,1964,2597),(628,1810,2222),(-682,1810,2222)],1,168,{0:[-23,1925,2601],1:[634,1872,2454],2:[-37,1772,2222],3:[-683,1872,2454]})
cyl('mask',[-806,2170,2251],[738,2170,2251],182)
for x,y in [(408,2368),(293,2110)]:tube('twins',x,y,2578,2805,21)
for za,zb,rad in [(2530,2679,176),(2650,3946,135),(3940,5600,114),(5594,7204,95)]:
 tube('barrel',0,2178,za,zb,rad)
tube('brake',0,2178,7150,7390,128)
for u in [1,-1]:
 q=[[x,2178+u*y,z] for x,y,z in [(-84,106,7343),(84,106,7343),(129,136,7799),(-129,136,7799)]]
 sheet('brake',q,1,-u*49,{1:[122,2178+u*143,7580],3:[-122,2178+u*143,7580]})
for z,rx in [(7553,220)]:
 q=[[x,2178+y,z] for x,y in [(-rx*.73,-114),(rx*.73,-114),(rx*.73,114),(-rx*.73,114)]]
 sheet('brake',q,2,-48,{0:[0,2024,z],1:[rx,2178,z],2:[0,2332,z],3:[-rx,2178,z]})
for u in [1,-1]:
 q=[[-100,2178-u*61,7798],[100,2178-u*61,7798],[113,2178+u*114,7798],[-113,2178+u*114,7798]]
 sheet('brake',q,2,-58,{0:[0,2178+u*56,7798],1:[161,2178+u*28,7798],2:[0,2178+u*153,7798],3:[-161,2178+u*28,7798]})
print('total',len(s.items),flush=True)
folder=Path(sys.argv[1]);folder.mkdir(exist_ok=False)
for row in rows:
 assert len(row['units'])==sum(x['zone']==row['name'] for x in s.labels)
write(folder/'plan.json',rows);write(Path('plan.json'),rows)
write(Path('hybrid-lock.json'),[f'part_{idx:03}' for idx,a in enumerate(s.labels) if a['kind']=='coons'])
assert len(s.items)==150
s.save(folder)
