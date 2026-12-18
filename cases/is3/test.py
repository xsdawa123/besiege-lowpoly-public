from mesh import *
from interfaces import project
for i in [0,1,2,3,6]:
 cfg=read('interfaces.json')[i]
 a=np.load('v1/gate/x1/%d.npz'%i)
 aa=a['src'];b=a['dst']
 all=project(t[(g<61)|(g>73)] if i!=3 else t[(g>=61)&(g<=73)],cfg)
 m=np.isfinite(all)&~np.isfinite(aa)
 print(i,'recovered',m.sum(),'empty',(~np.isfinite(all)).sum())
 for y,x in zip(*[j[::max(1,len(j)//7)] for j in np.where((b<aa-.096)|(b>aa+.096))]):
  print(np.round(np.add(cfg['origin'],.006*(np.array(cfg['col'])*(x+.5)+np.array(cfg['row'])*(y+.5))),3),round(aa[y,x],3),round(b[y,x],3),round(all[y,x],3))
