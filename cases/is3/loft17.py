# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from hybridfit.surface import Surface
# Targets specify outside rather than the centre sheet, order is clockwise as seen from +Z
ring=np.array([(-296,1810),(-274,2071),(0,2101),(275,2071),(298,1810),(264,1590),(0,1559),(-281,1586)],float)
middle=np.array([(-295,1815),(-244,2015),(0,2050),(245,2015),(303,1815),(236,1630),(0,1623),(-243,1628)],float)
front=np.array([(-162,1796),(-115,1911),(0,1962),(115,1911),(161,1796),(114,1683),(0,1634),(-114,1683)],float)
def skinfit(i):
 sc=np.array([38,38,32] if i in [2,4] else [36,36,36])*.00025
 def curve(r,z,limit):
  a,b,c=np.c_[r,np.full(8,z)][np.array([i,i+1,i+2])%8]
  if r is ring:
   for p,k in zip((a,b,c),[i,i+1,i+2]):
    if k in [3,4,5]: p[2]={3:2091,4:2091,5:2118}[k]
  if r is middle:
   for p,k in zip((a,b,c),[i,i+1,i+2]):
    if k==4:p[2]=2377
    if k in (0,8):p[2]=2322
  tangent=np.array([[0,1,0],[1,0,0],[0,-1,0],[-1,0,0]])
  return a-limit*tangent[i//2],b,c+limit*tangent[(i//2+1)%4]
 u,v,w=curve(ring,2081,11);a,b,c=curve(front,2589,7)
 h,j,l=curve(middle,2340,9)
 target=np.array([u,w,c,a,v,l,b,h]);base=target.copy()
 def surface(p):
  s=Surface(Spec(p[:4]*.0025,p[4:]*.0025,pos=p[0]*.0025,scale=sc,thickness=10))
  q,n=s.grid();sgn=np.sign(np.dot(n[2,2,:2],(s.machine(q[2,2])/.0025-[0,1796,0])[:2]))
  xyz=s.machine(q+sgn*s.h*n)/.0025
  return np.array([xyz[0,0],xyz[0,-1],xyz[-1,-1],xyz[-1,0],xyz[0,2:4].mean(0),xyz[2:4,-1].mean(0),xyz[-1,2:4].mean(0),xyz[2:4,0].mean(0)])
 for _ in range(8):base+=.75*(target-surface(base))
 pts=base[:4]*.0025
 rows[key['root']]['units'].append('part_%03d'%len(s.items))
 s.section='root'
 s.skin(Spec(pts,base[4:]*.0025,pos=pts[0],scale=sc,thickness=10))
for i in range(0,8,2):skinfit(i)

# +X offset plate. Construct around the actual aperture in plane XY.
def setting(x,y):
 d=y-1795
 return 2336-.235*(x-369)-(.00155 if d>=0 else .00181)*d*d+.043*d+max(0,352-x)*.075 - .69*max(0,309-x) + 3.0 + .065*max(0,1700-y)
def face(xy):
 x,y=xy
 return np.array([x,y,setting(x,y)])
def extendpair(l,r,margin):
 tangent=r-l
 tangent=tangent/np.linalg.norm(tangent[:2])
 return l-tangent*margin,r+tangent*margin
oc=[(255,1599),(429,1615),(430,1976),(257,2006)]
om=[(370,1594),(432,1796),(370,1992),(260,1796)]
def port(i):
 a=(i-1.5)*np.pi/2
 return [369+36.86*np.cos(a),1795+35.95*np.sin(a)]
for i in range(4):
 j=(i+1)%4
 a,b=extendpair(face(oc[i]),face(oc[j]),1.15)
 d,c=extendpair(face(port(i)),face(port(j)),.95)
 def mid(p,q):return face((p[:2]+q[:2])/2)
 pts=np.array([a,b,c,d])*.0025
 mids=np.array([face(om[i]),mid(b,c),face(port(i+.5)),mid(d,a)])*.0025
 if i==1:
  mids[2,2]-=.0025*5.4
  mids[0,2]-=.0025*2.2
 if i==3:
  mids[2,2]-=.0025*3.4
  mids[0,2]-=.0025*5.5
 rows[key['root']]['units'].append('part_%03d'%len(s.items))
 s.section='root'
 s.skin(Spec(pts,mids,pos=pts[0],scale=[.00068,.00068,.00387],thickness=10))
