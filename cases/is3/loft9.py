from hybridfit.surface import Surface
# Targets specify outside rather than the centre sheet, order is clockwise as seen from +Z
ring=np.array([(-262,1571),(-302,1810),(-286,2085),(0,2102),(287,2085),(335,1810),(273,1570),(0,1551)],float)
middle=np.array([(-216,1623),(-298,1805),(-233,2040),(0,2055),(235,2040),(355,1805),(223,1623),(0,1618)],float)
front=np.array([(-116,1680),(-165,1796),(-117,1913),(0,1962),(117,1913),(165,1796),(116,1680),(0,1634)],float)
def skinfit(i):
 def curve(r,z,limit):
  a,b,c=np.c_[r,np.full(8,z)][np.array([i,i+1,i+2])%8]
  ext=np.zeros(3);ext[(i//2)%2+1 if False else (1-i//2%2)]=limit*(1 if i<4 else -1)
  return a-ext,b,c+ext
 u,v,w=curve(ring,2081,10);a,b,c=curve(front,2589,6)
 h,j,l=curve(middle,2342,8)
 target=np.array([u,w,c,a,v,l,b,h]);base=target.copy()
 def surface(p):
  s=Surface(Spec(p[:4]*.0025,p[4:]*.0025,pos=p[0]*.0025,scale=[.009]*3,thickness=10))
  q,n=s.grid();sgn=np.sign(np.dot(n[2,2,:2],(s.machine(q[2,2])/.0025-[0,1796,0])[:2]))
  xyz=s.machine(q+sgn*s.h*n)/.0025
  return np.array([xyz[0,0],xyz[0,-1],xyz[-1,-1],xyz[-1,0],xyz[0].mean(0)*0+xyz[0,2:4].mean(0),xyz[2:4,-1].mean(0),xyz[-1,2:4].mean(0),xyz[2:4,0].mean(0)])
 for _ in range(8):base+=.75*(target-surface(base))
 co('root',base[:4],base[4:],36)
for i in range(0,8,2):skinfit(i)
