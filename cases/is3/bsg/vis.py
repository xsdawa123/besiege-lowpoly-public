exec(open('check_links.py').read().split('B=ET')[0])
import trimesh,io
for idx in [0,35]:
 stack=[];allv=[]
 for g,t,d in walk(ids[idx]):
  M=np.eye(4)
  if d:
   M[:3,:3]=rot([getattr(t.m_LocalRotation,k) for k in 'xyzw'])@np.diag(xyz(t.m_LocalScale))
   M[:3,3]=xyz(t.m_LocalPosition)
   M=stack[d-1]@M
  stack=stack[:d]+[M]
  for _,ptr in g.m_Component:
   if ptr.type.name=='MeshFilter':
    m=ptr.read().m_Mesh.read()
    v=trimesh.load(io.StringIO(m.export()),file_type='obj').vertices*[-1,1,1]@M[:3,:3].T+M[:3,3]
    print(idx,g.m_Name,v.min(0),v.max(0))
    if g.m_Name=='Vis':allv.extend(v)
 np.save('vis%d.npy'%idx,allv)
