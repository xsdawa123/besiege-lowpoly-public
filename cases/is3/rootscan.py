from sec import *
for i in [66,67,69,62]:
 m=tr.Trimesh(t[g==i].reshape(-1,3),np.arange(t[g==i].size//3).reshape(-1,3))
 print(i)
 for a in sorted(m.split(only_watertight=False),key=lambda j:-j.area)[:10]:
  print(len(a.faces),fmt(a.bounds,1000))
m=model(66)
for z in [2.10,2.13,2.17,2.2,2.24,2.27,2.30,2.32,2.34,2.37,2.4,2.43,2.46,2.49,2.52,2.55,2.58]:
 q=section(m,2,z)
 if len(q)>0: print(z,fmt(hull(q,.012),1000))
