from roof20 import *
sc=tr.load('trial20/back.glb',force='scene')
m=lambda i:sc.geometry[names[i]]
x=np.arange(275,501,1);z=np.arange(612,2020,1)
b=heights(m(128),x,z[:,None]);c=heights(tr.util.concatenate([m(i) for i in sides]),x,z[:,None]);h=heights(tr.util.concatenate([m(i) for i in (122,123,125,129)]),x,z[:,None])
e=c-b
for vis in (False,True):
 if vis:e[np.maximum(c,b)<h]=np.nan
 i,j=np.where(e>0)
 print(vis, x[j].min(),x[j].max(), z[i].min(),z[i].max(), np.nanmax(e))
for k in range(8,len(z),100):
 i=np.where(np.isfinite(b[k]))[0][-1]
 print(z[k],x[i],round(b[k,i],1),round(c[k,i],1),round(e[k,i],1))
import lip19 as l
l.cfg=[1,0,1,0]
for n in ['lip1010','roof1010']:
 p=l.grid(np.load(n+'.npy'))[0][0]
 print(n,p[2,-2].round(),p[2,-1].round(),p[3,-1].round())
