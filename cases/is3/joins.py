from stats7 import *
d=sys.argv[1]
r=sub(d);p=tr.load(Path(d)/'all.glb',force='scene')
parts=[p.geometry['part_%03d'%j] for j in range(134,139)]
for i in range(4):
 print(i,[(j,round(tr.boolean.intersection([parts[i],parts[j]]).volume*1e6,2)) for j in ((i+1)%4,4)])
ang=np.arange(0,360,.5);z=np.arange(2130,2581,2.5);src=polar(m,z,ang)
q=polar(r,z,ang)
print('largest deficit',np.nanmin(q-src),'coverage',np.isfinite(q).mean())
for i in range(0,360,15):
 u=slice(2*i,2*i+30);print(i,np.round(np.nanmean((q-src)[:,u].reshape(-1,30),axis=1)[::24]))
for case in ['trial6/model',d]:
 u=sub(case,['rear','base','Rcheek','Lcheek'])
 x,z=np.meshgrid(np.arange(-1.,1.,.005),np.arange(-.75,.2,.005))
 o=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
 hits=cast(engine(u),o,np.tile([0.,1.,0.],(len(o),1)))[:,1]; area=hits.reshape(x.shape)
 if case==d:
  print('underside missing and added',np.sum(~np.isfinite(area)&np.isfinite(old)),np.sum(~np.isfinite(old)&np.isfinite(area)),'large errors',np.sum(np.abs(area-old)>.04),'p99',np.nanpercentile(abs(area-old),99))
 else:old=area
