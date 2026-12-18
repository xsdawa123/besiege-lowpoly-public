from hybridfit.surface import Surface
# Targets specify outside rather than the centre sheet, order is clockwise as seen from +Z
ring=np.array([(-292,1810),(-268,2066),(0,2101),(265,2066),(383,1810),(330,1592),(0,1559),(-265,1586)],float)
middle=np.array([(-298,1815),(-232,2010),(0,2050),(237,2010),(312,1815),(232,1631),(0,1614),(-228,1631)],float)
front=np.array([(-165,1796),(-117,1913),(0,1962),(117,1913),(165,1796),(116,1680),(0,1634),(-116,1680)],float)
def skinfit(i):
 def curve(r,z,limit):
  a,b,c=np.c_[r,np.full(8,z)][np.array([i,i+1,i+2])%8]
  if r is ring:
   for p,k in zip((a,b,c),[i,i+1,i+2]):
    if k in [3,4,5]: p[2]={3:2163,4:2225,5:2200}[k]
  if r is middle:
   for p,k in zip((a,b,c),[i,i+1,i+2]):
    if k==4:p[2]=2366
  tangent=np.array([[0,1,0],[1,0,0],[0,-1,0],[-1,0,0]])
  return a-limit*tangent[i//2],b,c+limit*tangent[(i//2+1)%4]
 u,v,w=curve(ring,2081,11);a,b,c=curve(front,2589,7)
 h,j,l=curve(middle,2340,9)
 target=np.array([u,w,c,a,v,l,b,h]);base=target.copy()
 def surface(p):
  s=Surface(Spec(p[:4]*.0025,p[4:]*.0025,pos=p[0]*.0025,scale=[.009]*3,thickness=10))
  q,n=s.grid();sgn=np.sign(np.dot(n[2,2,:2],(s.machine(q[2,2])/.0025-[0,1796,0])[:2]))
  xyz=s.machine(q+sgn*s.h*n)/.0025
  return np.array([xyz[0,0],xyz[0,-1],xyz[-1,-1],xyz[-1,0],xyz[0,2:4].mean(0),xyz[2:4,-1].mean(0),xyz[-1,2:4].mean(0),xyz[2:4,0].mean(0)])
 for _ in range(8):base+=.75*(target-surface(base))
 co('root',base[:4],base[4:],36)
for i in range(0,8,2):skinfit(i)
