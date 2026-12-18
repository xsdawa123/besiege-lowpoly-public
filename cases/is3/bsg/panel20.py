# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from roof20 import *
def roof():
 # Slightly cambered transverse fit from the turret mesh. All dimensions in mm.
 a=np.array([482.,2276.,612.])
 b=np.array([409.,2215.,1260.])
 c=np.array([388.,2114.,2015.])
 flip=np.array([-1,1,1])
 q=np.array([a,a*flip,c*flip,c]);m=(q+np.roll(q,-1,axis=0))*.5;m[1]=b*flip;m[3]=b
 thick=56.
 # Inverse offset at the control stations
 for p in (q,m):
  slope=.078+.000059*(p[:,2]-612)
  p[:,1]-=thick/np.sqrt(1+slope*slope);p[:,2]-=thick*slope/np.sqrt(1+slope*slope)
 q*=.0025;m*=.0025
 return Spec(q,m,pos=q[0],scale=[thick*.00025]*3,thickness=10.)
if __name__=='__main__':
 sp=roof();s=checked(sp);p,n=s.grid()
 u=s.machine(p+10*n)*400;v=s.machine(p-10*n)*400
 top=u if u[0,0,1]>v[0,0,1] else v
 print(s.width,s.height,np.round(top[:,0],2),np.ptp(top[:,:,1],axis=1))
 np.save('section20.npy',top[:,0])
