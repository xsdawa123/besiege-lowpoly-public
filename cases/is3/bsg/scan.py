from export17 import *
D=load('init.geometry.json')
q=[i for i in D['shapes'] if i['role']=='target' and i['node']!=None]
p=np.array([u['center'] for u in q]);w=np.array([u['half'] for u in q]);R=np.array([u['axes'] for u in q]);n=np.array([u['block'] for u in q])
idx={j:i for i,j in enumerate(dict.fromkeys(n))}
def rank(c):
 a=np.linalg.norm(np.maximum(abs(np.einsum('ij,ijk->ik',p-c,R))-w,0),axis=1)
 return [(round(float(a[j]),3),idx[n[j]],p[j].round(2).tolist()) for j in a.argsort()[:3]]
for z in np.arange(-5,-.49,.5):print(z,rank([0,1.94,z]))
for i in [56,57,58,59,60,61,62,63,64,70,91,92,101]:
 rec=meta['records'][names[i]];a=rec['spec'];print(i,labels[i]['zone'],np.round(a['scale'],4),np.round(a['nodes'],3).tolist())
