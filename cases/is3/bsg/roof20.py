from export17 import *
import trimesh as tr
from hybridfit.ray import engine,cast
from hybridfit.codec import sample,entry,prism
d=Path('IS-3_150_R3')
rec=load(d/'skins.json')['records']
ref=tr.load(d/'back.glb',force='scene')
def part(i):return ref.geometry[names[i]]
def sub(indices):return tr.util.concatenate([part(i) for i in indices])
data=np.load('../input/mesh.npz')
orig=tr.Trimesh(data['v'],data['f'][slice(*data['offsets'][61:62+1])])
def heights(m,x,z):
 x,z=np.broadcast_arrays(x,z);o=np.c_[x.ravel(),np.full(x.size,2520),z.ravel()]*.001
 return (cast(engine(m),o,np.tile([0.,-1.,0.],(len(o),1)))[:,1]*1000).reshape(x.shape)
sides=[105,107,115,117]
if __name__=='__main__':
 for i in (128,129):
  print(i,np.round(part(i).vertices*1000).astype(int)[:12])
 for i in (105,107):
  p=part(i).vertices[:36].reshape(6,6,3);print(i,np.rint(np.rot90(p,-1 if i==105 else 0)[-1]*1000))
 x=np.array([0,290,330,350,375,400,420,450,470,500,550]);z=np.arange(680,2120,100)
 for m in [orig,sub([128,129]),sub(sides)]:
  print('z',x)
  for j,row in zip(z,heights(m,x,z[:,None])):print(j,' '.join(map(str,np.rint(np.nan_to_num(row)).astype(int))))
