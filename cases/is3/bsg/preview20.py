from roof20 import *
def smooth(scene,records):
 for j in [101,103,105,107,111,113,115,117,128]:
  m=scene.geometry[names[j]]
  sz=len(m.vertices)//2
  parts=[]
  for faces in (m.faces[m.faces.max(1)<sz],m.faces[m.faces.min(1)>=sz],m.faces[(m.faces.max(1)>=sz)&(m.faces.min(1)<sz)]):
   vs,fs=np.unique(faces,return_inverse=True)
   a=m.vertices[vs]
   fs=fs.reshape(-1,3)
   aa,bb,cc=a[fs].transpose(1,0,2)
   n=np.cross(bb-aa,cc-aa)
   ns=np.zeros_like(a)
   for i in range(3):np.add.at(ns,fs[:,i],n)
   ns/=np.linalg.norm(ns,axis=1,keepdims=True)
   parts.append((a,fs,ns))
  v,f=tr.util.append_faces([a for a,b,c in parts],[b for a,b,c in parts])
  scene.geometry[names[j]]=tr.Trimesh(v,f,vertex_normals=np.vstack([c for a,b,c in parts]),process=False)
 return scene
if __name__=='__main__':
 root=Path(sys.argv[1])
 scene=tr.load(root/'back.glb',force='scene')
 x=np.arange(265,501,2);z=np.arange(620,2061,2)
 for mesh in [ref,scene]:
  get=lambda i:mesh.geometry[names[i]]
  r=heights(get(128),x,z[:,None]);c=heights(tr.util.concatenate([get(i) for i in sides]),x,z[:,None])
  h=heights(tr.util.concatenate([get(i) for i in (122,123,125,129)]),x,z[:,None])
  e=c-r;e[np.maximum(c,r)<h]=np.nan
  print('excess',np.nanmax(e), 'mm, n outside',np.sum(e>0))
  for j in range(0,len(z),50):
   top=np.nanmax(e[j]) if np.isfinite(e[j]).any() else 0
   print(z[j],round(top,1),x[np.isfinite(e[j])][[0,-1]] if np.isfinite(e[j]).any() else 0)
 smooth(scene,load(root/'skins.json')['records']).export(str(root/'preview.glb'))
