from sec import *
from collections import Counter
d=Path('fit12/model');s=tr.load(d/'all.glb',force='scene')
lm=read(d/'units.json')
u=[s.geometry[i['node']] for i in lm]
b=np.array([z.bounds for z in u])
for i,m in enumerate(u):
 if i<56:continue
 k=np.where(((b[:,0]<b[i,1])&(b[:,1]>b[i,0])).all(1))[0]
 diff=tr.boolean.difference([m]+[u[j] for j in k if j!=i])
 print(i,lm[i]['zone'],round(diff.volume/m.volume,4),round(diff.volume*1e6))
