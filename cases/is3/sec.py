from mesh import *
import trimesh as tr
from hybridfit.ray import engine,cast
from geom import hull
def model(i):return tr.load(i,force='mesh') if str(i).endswith('glb') else tr.Trimesh(np.load('s%d-0.npy'%i).reshape(-1,3),np.arange(np.load('s%d-0.npy'%i).size//3).reshape(-1,3))
def section(m,axis,h):
 seg=tr.intersections.mesh_plane(m,np.eye(3)[axis],np.eye(3)[axis]*h)
 return np.delete(seg.reshape(-1,3),axis,1)
if __name__=='__main__':
 m=model(61)
 for y in [1.50,1.55,1.60,1.65,1.70,1.75,1.8,1.9,2,2.1,2.16,2.22,2.26]:
  q=section(m,1,y);q=q[q[:,0]>-.01];print(y,fmt(hull(q,.022),1000))
 for z in [-.65,-.5,-.2,.15,.4,.7,.9,1.2,1.5,1.8,2,2.1,2.2,2.28]:
  q=section(m,2,z);q=q[q[:,0]>=-.012];print('z',z,fmt(hull(q,.012),1000))
 for i in [59,60,66,16,42]:
  q=pts(i);print(i,fmt(hull(q[:,[2,1]],.014),1000))
 for i in [2,3,4,5,6,7,8,9,10,11,75,77,79,81,83,85,87,89,96,98,100,102,15,63,65,70,71,72]:
  q=pts(i);print(i,fmt([q.min(0),q.max(0)],1000))
