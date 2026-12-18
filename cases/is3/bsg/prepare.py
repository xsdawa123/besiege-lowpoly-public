from export17 import *
from hybridfit.codec import controls,entry,sample
import copy
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
records=copy.deepcopy(meta['records'])
def change(i):
 k=names[i];rec=records[k];sp=Spec(**rec['spec']);q=np.array(sp.nodes)
 t=checked(sp);p,n=t.grid();d=t.linear.astype(float)@n[0,0].astype(float)*10
 assert rec['kind']=='prism4' and rec['curved_edges']==0
 if i in (59,91,92):
  # Re-express rectangular slabs about the short axis with all vertices unchanged.
  pts=np.array([q+d,q-d]).reshape(-1,3)
  center=pts.mean(0);dx,dy,dz=np.ptp(pts,axis=0)*.5
  q=center+np.array([[-dx,0,-dz],[dx,0,-dz],[dx,0,dz],[-dx,0,dz]])
  d=np.array([0,dy,0])
 elif labels[i]['zone'].endswith('track'):
  # Keep the outer plane and every longitudinal/vertical corner. Only the buried edge varies.
  j=i%28
  offset=[0,.036,-.018,.018,-.018,.018,-.018,.018,-.018,.018,-.036][j]
  side=np.sign(q[0,0]);q[:,0]+=side*offset
  d=np.array([abs(d[0])-offset,0.,0.])
 elif i==56:
  q[:,2]+=[-.094,-.105,0,.094]
 elif i==60:
  q[:,1]-=.006;d=np.array([0.,abs(d[1])+.006,0.])
 elif i in [62,76]:
  q[:,2]-=.055;d=np.array([0.,0.,abs(d[2])+.055])
 elif i in [70,84]:
  q[:,2]+=.088;d=np.array([0.,0.,abs(d[2])-.088])
 elif i in [64,78]:
  if d[1]>0:d=-d
  q+=d*.06;d*=1.06
 else:raise ValueError(i)
 records[k]=entry(controls(q,d),rec['kind'],[k])
for i in [*range(11),*range(28,39),56,59,60,62,76,64,70,78,84,91,92]:change(i)
err=write_records(out,records,2.5)
print('roundtrip',err)
write(out.with_suffix('.bsg'),out/'skins.blocks.xml',[0,1.971,-3.78],[3.88,.70,9.85],([0,2.2,-2.7],[0,2.2,6.22],55))

# The shoulder regression compares both saves from their own decoded skin grids.
import trimesh as tr
scene = tr.Scene()
for name, (_, sp) in zip(names, read_bsg(out.with_suffix('.bsg')), strict=True):
    mesh = sample(sp, 2.5)
    if mesh.volume < 0:
        mesh.invert()
    scene.add_geometry(mesh, geom_name=name, node_name=name)
scene.export(str(out/'back.glb'))
