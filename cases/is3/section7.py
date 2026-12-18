from sec import *
m=model(66)
def polar(m,z,ang):
 z,ang=np.meshgrid(z,ang,indexing='ij');x,y=np.cos(ang.ravel()*np.pi/180),np.sin(ang.ravel()*np.pi/180)
 d=np.c_[x,y,x*0];center=np.c_[x*0,x*0+1.796,z.ravel()*.001]
 hit=cast(engine(m),center+.62*d,-d)
 return np.linalg.norm(center-hit,axis=1).reshape(z.shape)*1000
if __name__=='__main__':
 z=np.arange(2130,2590,30)
 print('     0   22   45   67  90 112  135   157  180  202  225  247  270  292 315 338')
 for h,q in zip(z,polar(m,z,np.arange(0,360,22.5))):print(h,' '.join('%3.0f'%w for w in q))
