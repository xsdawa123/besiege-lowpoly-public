from sec import *
m=model(66)
for i in m.facets:
 a=m.area_faces[i].sum();q=m.triangles[i].reshape(-1,3)
 if q[:,0].max()>.338 and a>.00045:
  print('area %.4f'%a,'normal',fmt(m.face_normals[i[0]]),fmt([q.min(0),q.max(0)],1000),len(i))
print('vertices')
p=m.vertices;print(fmt(p[(p[:,0]>.301)&((p[:,1]>1.88)|(p[:,1]<1.71))],1000)[:1100])
for x in [.309,.357,.392,.41,.429]:
 q=section(m,0,x);print(x,fmt(hull(q,.005),1000))
