# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import numpy as np,trimesh as tr,sys,json,uuid,copy
import xml.etree.ElementTree as E
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from numpy.linalg import norm
def unit(x):return x/norm(x)
def basis(n):
 u=unit(np.cross(n,np.eye(3)[abs(n).argmin()]))
 return np.array([u,np.cross(n,u)])
def cylinder(a,b,r):
 a,b=np.array(a),np.array(b)
 uv=basis(unit(b-a))
 t=np.arange(8)*np.pi/4
 p=(a+b)/2+r*np.c_[np.cos(t),np.sin(t)]@uv
 return p[::2],(b-a)/2,p[1::2]
def prism(q,d):
 q=np.array(q);d=np.array(d)/2
 return q+d,d,None
def sheet(q,h=.014):
 q=np.array(q);v=unit(np.cross(q[1]-q[0],q[2]-q[0]))*h
 return q-v,v,None
def readmesh(src,skip=()):
 scene=tr.load(src,force='scene')
 for name in sorted(scene.graph.nodes_geometry):
  if name in skip:continue
  mat,geo=scene.graph[name];m=scene.geometry[geo].copy().apply_transform(mat);m.merge_vertices()
  v=m.vertices
  if len(v) in (6,8):
   found=[]
   for f in m.facets if len(v)==8 else [[i] for i in range(len(m.faces))]:
    idx=np.unique(m.faces[f])
    if len(idx)*2!=len(v):continue
    a=v[idx];b=np.delete(v,idx,axis=0);d=b.mean(0)-a.mean(0)
    if norm((a+d)[:,None,:]-b,axis=2).min(1).max()>2e-5:continue
    n=m.face_normals[f[0]]
    a=a[ConvexHull(a@basis(n).T).vertices]
    found.append((abs(n@d)/norm(d),norm(d),a,d))
   if found:
    _,_,a,d=max(found,key=lambda z:(round(z[0],5),z[1]))
    yield name,'prism',prism(a,d);continue
  caps=[np.unique(m.faces[f]) for f in m.facets if len(f)>=6]
  if len(caps)==2:
   a,b=[v[i].mean(0) for i in caps];r=norm(v[caps[0]]-a,axis=1).max()
   if np.allclose(norm(v[caps[0]]-a,axis=1).max(),norm(v[caps[1]]-b,axis=1).max()):
    yield name,'circle',cylinder(a,b,r);continue
  for i,q in enumerate(m.triangles):yield name+'_'+str(i),'triangle',sheet(q)
def transform(n,d,t):
 if n@d<0:n=-n
 u=d/t;h=n@u
 assert h>1e-8
 A=np.outer(u,u)+h*h*(np.eye(3)-np.outer(n,n))
 val,R=np.linalg.eigh(A)
 if np.linalg.det(R)<0:R[:,0]*=-1
 return np.sqrt(val),Rotation.from_matrix(R).as_quat()
def fmt(x):return format(float(x),'.17g')
def vec(el,v):el.attrib.update(zip('xyzw',map(fmt,v)))
def field(el,k):return el.find("Data/*[@key='"+k+"']")
